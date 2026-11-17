"""Two-tower fine-tuning for rel-hm user-item-purchase: every article is scored for every customer.

    score(v, a) = u_v . w_a     (see src/models/twotower.py)

Training: sampled softmax with uniformly sampled negatives (basejepa.rec_losses). Evaluation ranks
all articles and reports RelBench's `task.evaluate` (MAP@12, precision, recall). Best epoch by
validation MAP; test is evaluated once with that epoch's weights.

Options shared with the ID-GNN script (template variables of the config):
  --gnn_layers N   number of GNN layers (0 = number of sampling hops)
  --same_cutoff 1  every training batch comes from one cutoff date
  --link 1         linked forest in the customer tower (needs same_cutoff; validation and test rows
                   share one cutoff). The test set is then also evaluated in a second, permuted
                   batch order to report how much the metric depends on the batch composition.

Usage (environment, TVE root):
  python src/train_twotower.py -c /workspace/configs/rel-hm/ft-rec-128.yaml --user_fraction 0.1 \
      --gnn_layers 0 --same_cutoff 0 --link 0 --num_runs 3 --num_workers 3 --gpus '[0]' \
      --name <n> --note <n> [--checkpoint <backbone.pth>]
"""
import copy
import json
import os
import signal

import numpy as np
import rootutils
import torch
from tqdm.rich import tqdm

import warnings
warnings.filterwarnings("ignore")

import wandb

from relbench.base import RecommendationTask
from relbench.modeling.loader import SparseTensor

rootutils.setup_root('.', indicator='.project-root', pythonpath=True)

from src.helpers.basejepa_train_helper import gnn_layers, table_locality_key
from src.helpers.dataset_helper import get_data
from src.helpers.model_helper import get_conv_layer, get_hetero_encoder
from src.helpers.rec_helper import (
    TUNE_METRIC, make_rec_loader, save_test_ap, set_loader_epoch, subsample_users, unpermute,
)
from src.helpers.save_helper import load_backbone_checkpoint
from src.models.twotower import TwoTower
from src.utils.io_utils import (
    parse_cfg_args, parse_train_args, load_config, get_device, create_log_dir, print_config_tree,
    handle_exit, init_process_group, destroy_process_group, setup_cfg, setup_wandb,
    infer_dataset_task, sanity_check,
)
from src.utils.io_utils import rank_zero_print as print
from src.utils.random_utils import set_random_seed
from src.utils.wandb_utils import set_wandb_directories

from basejepa.forest import assert_single_cutoff, link_forest
from basejepa.rec_losses import sampled_softmax_loss

set_wandb_directories()


def maybe_link(batch, src, link):
    if link:
        assert_single_cutoff(batch, src)
        batch = link_forest(batch, types=(link,))
    return batch


def train_epoch(cfg, model, task, loader, sparse, dst_tf, optimizer, device, link):
    model.train()
    src = task.src_entity_table
    num_dst, num_neg = task.num_dst_nodes, int(cfg.rec.num_negatives)
    loss_sum = torch.zeros((), device=device)
    count = steps = 0
    total = min(len(loader), cfg.train.max_steps_per_epoch)
    for batch in tqdm(loader, total=total, desc="two-tower training"):
        batch = batch.to(device)
        input_id = batch[src].input_id
        bs = input_id.numel()
        pair_seed, pos_dst = sparse[input_id]                     # positives: (seed index, article id)
        neg_dst = torch.randint(0, num_dst, (num_neg,), device=device)
        cand, inv = torch.unique(torch.cat([pos_dst, neg_dst]), return_inverse=True)
        is_negative = torch.zeros(cand.numel(), dtype=torch.bool, device=device)
        is_negative[inv[pos_dst.numel():]] = True
        u = model.src_embed(maybe_link(batch, src, link), src)   # [bs, d]
        w = model.dst_embed(dst_tf[cand], cand)                   # [C, d]
        loss = sampled_softmax_loss(u @ w.t(), pair_seed, inv[:pos_dst.numel()], is_negative)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * bs
        count += bs
        steps += 1
        if steps > cfg.train.max_steps_per_epoch:   # same (+1) step count as TVE's loops
            break
    return float(loss_sum) / max(count, 1)


@torch.no_grad()
def embed_articles(model, dst_tf, num_dst, device, chunk=16384):
    model.eval()
    out = []
    for start in range(0, num_dst, chunk):
        idx = torch.arange(start, min(start + chunk, num_dst), device=device)
        out.append(model.dst_embed(dst_tf[idx], idx))
    return torch.cat(out, dim=0)


@torch.no_grad()
def predict(model, task, loader, dst_tf, device, link):
    """Top-k article ids per row of the loader, ranking all articles."""
    model.eval()
    src = task.src_entity_table
    w = embed_articles(model, dst_tf, task.num_dst_nodes, device)
    preds = []
    for batch in tqdm(loader, desc="two-tower eval"):
        batch = batch.to(device)
        u = model.src_embed(maybe_link(batch, src, link), src)
        preds.append(torch.topk(u @ w.t(), k=task.eval_k, dim=1).indices)
    return torch.cat(preds, dim=0).cpu().numpy()


def main(cfg, cfg_file):
    device = get_device(cfg)
    setup_cfg(cfg)
    log_dir = create_log_dir(cfg, cfg_file, "")
    setup_wandb(cfg, log_dir)
    print_config_tree(cfg, save_to_file=True, output_dir=log_dir)

    data_dict = get_data(cfg, device)
    task = data_dict["task"]
    assert isinstance(task, RecommendationTask)
    src, dst = task.src_entity_table, task.dst_entity_table
    same_cutoff = bool(cfg.rec.same_cutoff)
    link = dst if cfg.rec.link else None
    assert not link or same_cutoff, "linking requires same-cutoff batches (leakage rule)"

    train_table = subsample_users(data_dict["train_table"], task, cfg.rec.train_user_fraction,
                                  cfg.rec.subsample_seed)
    print(f"Training rows: {len(train_table.df)} (user fraction {cfg.rec.train_user_fraction})")
    data = data_dict["data"]
    locality_key = table_locality_key(cfg.rec, data_dict, train_table) if same_cutoff else None
    train_loader, train_input = make_rec_loader(cfg, data, train_table, task, True, same_cutoff,
                                                locality_key=locality_key)
    val_loader, _ = make_rec_loader(cfg, data, data_dict["val_table"], task, False)
    test_loader, _ = make_rec_loader(cfg, data, data_dict["test_table"], task, False)
    # Second test pass in a fixed permuted order: batch-composition sensitivity of the linked forest.
    perm = torch.randperm(len(data_dict["test_table"].df), generator=torch.Generator().manual_seed(2026))
    test_loader_perm, _ = make_rec_loader(cfg, data, data_dict["test_table"], task, False, perm=perm)
    sparse = SparseTensor(train_input.dst_nodes[1], device=device)
    dst_tf = data[dst].tf.to(device)

    per_seed = {"val": {}, "test": {}, "test_permuted": {}}
    curves = []
    for run in range(cfg.num_runs):
        set_random_seed(cfg.seed + run)
        model = TwoTower(
            data=data, schema_graph=data_dict["schema_graph"],
            schema_line_graph=data_dict["schema_line_graph"], dst_table=dst,
            col_stats_dict=data_dict["col_stats_dict"], hetero_encoder_cls=get_hetero_encoder(cfg),
            hetero_encoder_kwargs={"out_channels": cfg.model.conv.kwargs.channels, **cfg.model.hetero_encoder.kwargs},
            temporal_encoder_kwargs={"out_channels": cfg.model.conv.kwargs.channels, **cfg.model.temporal_encoder.kwargs},
            conv_cls=get_conv_layer(cfg),
            conv_kwargs={**cfg.model.conv.kwargs},
            shallow_list=cfg.model.shallow_list,
        ).to(device)
        if cfg.checkpoint:
            load_backbone_checkpoint(model, None, cfg.checkpoint, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.optimizer.lr)

        best_val, best_state, best_epoch, run_curve = -1.0, None, -1, []
        for epoch in range(cfg.train.num_epochs):
            set_loader_epoch(train_loader, epoch + run * cfg.train.num_epochs)
            loss = train_epoch(cfg, model, task, train_loader, sparse, dst_tf, optimizer, device, link)
            val_metrics = task.evaluate(predict(model, task, val_loader, dst_tf, device, link), data_dict["val_table"])
            run_curve.append({"epoch": epoch + 1, "train_loss": loss, **{f"val_{k}": float(v) for k, v in val_metrics.items()}})
            print(f"run {run+1} epoch {epoch+1}: loss {loss:.4f} val {val_metrics}")
            if val_metrics[TUNE_METRIC] > best_val:
                best_val, best_epoch = val_metrics[TUNE_METRIC], epoch + 1
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        val_metrics = task.evaluate(predict(model, task, val_loader, dst_tf, device, link), data_dict["val_table"])
        test_pred = predict(model, task, test_loader, dst_tf, device, link)
        test_metrics = task.evaluate(test_pred)
        save_test_ap(log_dir, run, task, test_pred, test_metrics)
        np.save(os.path.join(log_dir, f"run{run + 1}-best-test-pred.npy"), test_pred)
        results = [("val", val_metrics), ("test", test_metrics)]
        if link:
            perm_pred = unpermute(predict(model, task, test_loader_perm, dst_tf, device, link), perm)
            perm_metrics = task.evaluate(perm_pred)
            save_test_ap(log_dir, run, task, perm_pred, perm_metrics, tag="best-test-ap-permuted")
            results.append(("test_permuted", perm_metrics))
        print(f"run {run+1}: best epoch {best_epoch}, " + ", ".join(f"{s} {m}" for s, m in results))
        for split, metrics in results:
            for k, v in metrics.items():
                per_seed[split].setdefault(k, []).append(float(v))
        curves.append({"run": run + 1, "best_epoch": best_epoch, "curve": run_curve})

    record = {
        "dataset": cfg.dataset.cls, "task": cfg.dataset.task, "head": "twotower", "name": cfg.name, "note": cfg.note,
        "git_commit": cfg.get("sha", "unknown"), "checkpoint": cfg.checkpoint, "lr": cfg.optimizer.lr,
        "channels": cfg.model.conv.kwargs.channels, "gnn_layers": cfg.model.conv.kwargs.num_layers,
        "same_cutoff": same_cutoff, "link": bool(link), "num_negatives": int(cfg.rec.num_negatives),
        "batch_size": cfg.train.batch_size,
        "num_epochs": cfg.train.num_epochs, "max_steps_per_epoch": cfg.train.max_steps_per_epoch,
        "train_user_fraction": cfg.rec.train_user_fraction, "seeds": [cfg.seed + r for r in range(cfg.num_runs)],
        "wandb_run_id": getattr(wandb.run, "id", None), "log_dir": log_dir, "per_seed": per_seed,
    }
    with open(os.path.join(log_dir, "per_seed_results.json"), "w") as f:
        json.dump(record, f, indent=1)
    with open(os.path.join(log_dir, "curves.json"), "w") as f:
        json.dump(curves, f, indent=1)
    print(json.dumps(per_seed, indent=1))
    wandb.finish()


if __name__ == '__main__':
    signal.signal(signal.SIGINT, handle_exit)
    args, unparsed = parse_cfg_args()
    args, vars = parse_train_args(args, unparsed)
    cfg = load_config(args.config, context=vars)
    cfg.sha = os.environ.get("GIT_COMMIT", "unknown")
    sanity_check(cfg)
    cfg.sweep = False
    cfg.dataset.cls, cfg.dataset.task = infer_dataset_task(cfg, args.config)
    cfg.model.conv.kwargs.num_layers = gnn_layers(cfg)
    init_process_group(cfg)
    main(cfg, args.config)
    destroy_process_group()

"""ID-GNN fine-tuning for rel-hm user-item-purchase (port of RelBench v1.1.0 examples/idgnn_link.py
onto TVE's backbone so that pretrained backbone checkpoints can be evaluated).

Differences from the RelBench example, all shared by every method: TVE's backbone (mean
aggregation, LayerNorm, residual GraphSAGE), the optional low-label setting (a fixed random
fraction of training users), and multiple seeds per process. Best epoch is chosen by validation
MAP; test is evaluated once with that epoch's weights.

Usage (container, TVE root):
  python src/train_idgnn.py -c /workspace/configs/rel-hm/ft-user-item-purchase-128.yaml \
      --num_runs 3 --num_workers 3 --gpus '[0]' --name <n> --note <n> [--checkpoint <backbone.pth>]
"""
import copy
import json
import os
import signal

import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from tqdm.rich import tqdm

import warnings
warnings.filterwarnings("ignore")

import wandb

from relbench.base import RecommendationTask
from relbench.modeling.loader import SparseTensor

rootutils.setup_root('.', indicator='.project-root', pythonpath=True)

from src.helpers.dataset_helper import get_data
from src.helpers.model_helper import get_conv_layer, get_hetero_encoder
from src.helpers.basejepa_train_helper import gnn_layers, table_locality_key
from src.helpers.rec_helper import TUNE_METRIC, make_rec_loader, save_test_ap, set_loader_epoch, subsample_users
from src.helpers.save_helper import load_backbone_checkpoint
from src.models.idgnn import IDGNN
from src.utils.io_utils import (
    parse_cfg_args, parse_train_args, load_config, get_device, create_log_dir, print_config_tree,
    handle_exit, init_process_group, destroy_process_group, setup_cfg, setup_wandb,
    infer_dataset_task, sanity_check,
)
from src.utils.io_utils import rank_zero_print as print
from src.utils.random_utils import set_random_seed
from src.utils.wandb_utils import set_wandb_directories

set_wandb_directories()

def train_epoch(cfg, model, task, loader, sparse, optimizer, device):
    model.train()
    src, dst = task.src_entity_table, task.dst_entity_table
    loss_sum = torch.zeros((), device=device)
    count = 0
    steps = 0
    total = min(len(loader), cfg.train.max_steps_per_epoch)
    for batch in tqdm(loader, total=total, desc="ID-GNN training"):
        batch = batch.to(device)
        out = model.forward_dst_readout(batch, src, dst).flatten()
        bs = batch[src].batch_size
        src_batch, dst_index = sparse[batch[src].input_id]
        target = torch.isin(batch[dst].batch + bs * batch[dst].n_id, src_batch + bs * dst_index).float()
        loss = F.binary_cross_entropy_with_logits(out, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * out.numel()
        count += out.numel()
        steps += 1
        if steps > cfg.train.max_steps_per_epoch:   # same (+1) step count as TVE's loops
            break
    return float(loss_sum) / max(count, 1)


@torch.no_grad()
def predict(model, task, loader, device):
    model.eval()
    src, dst = task.src_entity_table, task.dst_entity_table
    preds = []
    for batch in tqdm(loader, desc="ID-GNN eval"):
        batch = batch.to(device)
        out = model.forward_dst_readout(batch, src, dst).flatten()
        bs = batch[src].batch_size
        scores = torch.zeros(bs, task.num_dst_nodes, device=device)
        scores[batch[dst].batch, batch[dst].n_id] = torch.sigmoid(out)
        preds.append(torch.topk(scores, k=task.eval_k, dim=1).indices)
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
    train_table = subsample_users(data_dict["train_table"], task, cfg.rec.train_user_fraction,
                                  cfg.rec.subsample_seed)
    print(f"Training rows: {len(train_table.df)} (user fraction {cfg.rec.train_user_fraction})")
    # The ID-GNN head scores the copy of an article inside each seed's own subgraph, so it needs
    # disjoint trees: it is never run on a linked forest. Same-cutoff batches are optional.
    same_cutoff = bool(cfg.rec.get("same_cutoff", 0))
    locality_key = table_locality_key(cfg.rec, data_dict, train_table) if same_cutoff else None
    train_loader, train_input = make_rec_loader(cfg, data_dict["data"], train_table, task, True, same_cutoff,
                                                locality_key=locality_key)
    val_loader, _ = make_rec_loader(cfg, data_dict["data"], data_dict["val_table"], task, False)
    test_loader, _ = make_rec_loader(cfg, data_dict["data"], data_dict["test_table"], task, False)
    sparse = SparseTensor(train_input.dst_nodes[1], device=device)

    per_seed = {"val": {}, "test": {}}
    curves = []
    for run in range(cfg.num_runs):
        set_random_seed(cfg.seed + run)
        model = IDGNN(
            data=data_dict["data"], schema_graph=data_dict["schema_graph"],
            schema_line_graph=data_dict["schema_line_graph"], out_channels=1,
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
            loss = train_epoch(cfg, model, task, train_loader, sparse, optimizer, device)
            val_metrics = task.evaluate(predict(model, task, val_loader, device), data_dict["val_table"])
            run_curve.append({"epoch": epoch + 1, "train_loss": loss, **{f"val_{k}": float(v) for k, v in val_metrics.items()}})
            print(f"run {run+1} epoch {epoch+1}: loss {loss:.4f} val {val_metrics}")
            if val_metrics[TUNE_METRIC] > best_val:
                best_val, best_epoch = val_metrics[TUNE_METRIC], epoch + 1
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        val_metrics = task.evaluate(predict(model, task, val_loader, device), data_dict["val_table"])
        test_pred = predict(model, task, test_loader, device)
        test_metrics = task.evaluate(test_pred)
        save_test_ap(log_dir, run, task, test_pred, test_metrics)   # per-user AP for the paired bootstrap
        np.save(os.path.join(log_dir, f"run{run + 1}-best-test-pred.npy"), test_pred)
        print(f"run {run+1}: best epoch {best_epoch}, val {val_metrics}, test {test_metrics}")
        for split, metrics in [("val", val_metrics), ("test", test_metrics)]:
            for k, v in metrics.items():
                per_seed[split].setdefault(k, []).append(float(v))
        curves.append({"run": run + 1, "best_epoch": best_epoch, "curve": run_curve})

    record = {
        "dataset": cfg.dataset.cls, "task": cfg.dataset.task, "head": "idgnn", "name": cfg.name, "note": cfg.note,
        "git_commit": cfg.get("sha", "unknown"), "checkpoint": cfg.checkpoint, "lr": cfg.optimizer.lr,
        "channels": cfg.model.conv.kwargs.channels, "gnn_layers": cfg.model.conv.kwargs.num_layers,
        "same_cutoff": same_cutoff, "link": False, "batch_size": cfg.train.batch_size,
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
    cfg.model.conv.kwargs.num_layers = gnn_layers(cfg)   # hops unless model.gnn_layers is set
    init_process_group(cfg)
    main(cfg, args.config)
    destroy_process_group()

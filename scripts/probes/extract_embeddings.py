"""Frozen customer embeddings for the information probes.

For each method's backbone checkpoint (or a random initialisation for "scratch"), embeds every
probe pair (customer, t) from its temporal neighbourhood at seed time t, exactly as fine-tuning
would see it, in eval mode. Saves data/probes/emb_<method>.npy (rows aligned with probe_set.parquet).

Run inside the container from the TVE root:
  python /workspace/scripts/probes/extract_embeddings.py --methods scratch tve1 basejepa ...
Checkpoint paths are read from /workspace/logs/main/logdir_pt-user-<method>.txt (the cells of the
2x2 design from logdir_pt-user-forest-<cell>.txt).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import NeighborLoader

sys.path.insert(0, "/workspace/tests")
from conftest import load_cfg  # noqa: E402
from relbench.modeling.utils import to_unix_time  # noqa: E402
from src.helpers.dataset_helper import get_data  # noqa: E402
from src.helpers.model_helper import get_conv_layer, get_hetero_encoder  # noqa: E402
from src.helpers.save_helper import load_backbone_checkpoint  # noqa: E402
from src.models.baseline import Baseline  # noqa: E402
from src.utils.random_utils import set_random_seed  # noqa: E402
from basejepa.batching import SameCutoffBatchSampler  # noqa: E402
from basejepa.forest import assert_single_cutoff, link_forest  # noqa: E402

CKPT_FILE = {"tve1": "epoch81.pth", "basejepa": "run1-final.pth"}
# The 2x2 design (linked-forest study): depth 3, same-cutoff batches; the item cells carry article ID
# embeddings; the linked cells embed a customer inside the linked forest of its batch.
FOREST = {"control": (False, False), "link": (True, False), "item": (False, True), "full": (True, True)}


def spec(method):
    """(gnn layers, shallow list, same-cutoff batches, link) of a method's encoder."""
    if method in FOREST:
        link, item = FOREST[method]
        return 3, (["article"] if item else []), True, link
    return 2, [], False, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["scratch", "tve1", "basejepa", "control", "link", "item", "full"])
    ap.add_argument("--root", default="user")
    args = ap.parse_args()

    cfg = load_cfg(path="/workspace/configs/rel-hm/ft-user-churn-128.yaml", batch_size=512, task="user-churn")
    cfg.train.num_workers = 3
    device = torch.device("cuda")
    data_dict = get_data(cfg, device)
    probe = pd.read_parquet("data/probes/probe_set.parquet")
    nodes = torch.from_numpy(probe["customer_id"].to_numpy().astype(np.int64))
    time = torch.from_numpy(to_unix_time(probe["timestamp"]))

    for method in args.methods:
        set_random_seed(43)
        layers, shallow, same_cutoff, link = spec(method)
        model = Baseline(
            data=data_dict["data"], schema_graph=data_dict["schema_graph"],
            schema_line_graph=data_dict["schema_line_graph"], out_channels=1,
            col_stats_dict=data_dict["col_stats_dict"], hetero_encoder_cls=get_hetero_encoder(cfg),
            hetero_encoder_kwargs={"out_channels": 128, **cfg.model.hetero_encoder.kwargs},
            temporal_encoder_kwargs={"out_channels": 128, **cfg.model.temporal_encoder.kwargs},
            conv_cls=get_conv_layer(cfg), conv_kwargs={**cfg.model.conv.kwargs, "num_layers": layers},
            shallow_list=shallow,
        ).to(device)
        if method in FOREST:
            with open(f"/workspace/logs/main/logdir_pt-{args.root}-forest-{method}.txt") as f:
                ckpt = os.path.join(f.read().strip(), "run1-final.pth")
            load_backbone_checkpoint(model, None, ckpt, device)
        elif method != "scratch":
            with open(f"/workspace/logs/main/logdir_pt-{args.root}-{method}.txt") as f:
                ckpt = os.path.join(f.read().strip(), CKPT_FILE[method])
            load_backbone_checkpoint(model, None, ckpt, device)
        model.eval()
        torch.manual_seed(0)       # same neighbour samples for every method
        common = dict(num_neighbors=cfg.train.num_neighbors, time_attr="time",
                      input_nodes=("customer", nodes), input_time=time, subgraph_type=cfg.train.subgraph_type,
                      temporal_strategy=cfg.train.temporal_strategy, num_workers=cfg.train.num_workers)
        if same_cutoff:   # one cutoff per batch, fixed order (deterministic linked forest)
            sampler = SameCutoffBatchSampler(time, 512, shuffle=False)
            order = torch.tensor([i for b in sampler for i in b])
            loader = NeighborLoader(data_dict["data"], batch_sampler=sampler, **common)
        else:
            order = torch.arange(len(nodes))
            loader = NeighborLoader(data_dict["data"], batch_size=512, shuffle=False, **common)
        embs = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                bs = batch["customer"].batch_size
                if link:
                    assert_single_cutoff(batch, "customer")
                    batch = link_forest(batch, types=("article",))
                x = model.encoder(batch.tf_dict)
                rel = model.temporal_encoder(batch["customer"].seed_time, batch.time_dict, batch.batch_dict)
                for nt, r in rel.items():
                    x[nt] = x[nt] + r
                for nt, embedding in model.embedding_dict.items():
                    x[nt] = x[nt] + embedding(batch[nt].n_id)
                x = model.gnn(x, batch.edge_index_dict)
                embs.append(x["customer"][:bs].float().cpu())
        emb = torch.empty(len(nodes), embs[0].size(1))
        emb[order] = torch.cat(embs)          # back to the row order of probe_set.parquet
        emb = emb.numpy()
        np.save(f"data/probes/emb_{method}.npy", emb)
        print(method, emb.shape, "mean per-dim std", float(emb.std(0).mean()))


if __name__ == "__main__":
    main()

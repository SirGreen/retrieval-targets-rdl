"""Shared pieces of the recommendation fine-tuning scripts (ID-GNN and two-tower heads)."""
import os
from typing import Optional

import numpy as np
import torch
from torch_geometric.loader import NeighborLoader

from relbench.base import RecommendationTask, Table
from relbench.modeling.graph import get_link_train_table_input

from basejepa.batching import SameCutoffBatchSampler
from src.utils.io_utils import rank_zero_print as print

TUNE_METRIC = "link_prediction_map"


def subsample_users(table: Table, task: RecommendationTask, fraction: float, seed: int) -> Table:
    """Low-label setting: keep all training rows of a fixed random `fraction` of training users."""
    if fraction >= 1.0:
        return table
    users = np.sort(table.df[task.src_entity_col].unique())
    rng = np.random.default_rng(seed)
    keep = rng.choice(users, size=int(round(fraction * len(users))), replace=False)
    df = table.df[table.df[task.src_entity_col].isin(keep)].reset_index(drop=True)
    return Table(df=df, fkey_col_to_pkey_table=table.fkey_col_to_pkey_table, pkey_col=table.pkey_col,
                 time_col=table.time_col)


def make_rec_loader(cfg, data, table, task, shuffle: bool, same_cutoff: bool = False,
                    perm: Optional[torch.Tensor] = None, locality_key: Optional[torch.Tensor] = None):
    """Customer-rooted loader over the rows of a recommendation table.

    same_cutoff: draw every training batch from one cutoff date (the 2x2 design; required for
        linking). Validation and test tables have a single cutoff, so their sequential batches are
        same-cutoff by construction.
    perm: evaluate the rows in this order instead of table order (batch-composition sensitivity of
        the linked forest); predictions must be mapped back with `unpermute`.
    """
    table_input = get_link_train_table_input(table, task)
    nodes, time = table_input.src_nodes[1], table_input.src_time
    if perm is not None:
        assert not shuffle
        nodes, time = nodes[perm], time[perm]
    common = dict(
        num_neighbors=cfg.train.num_neighbors,
        time_attr="time",
        input_nodes=(table_input.src_nodes[0], nodes),
        input_time=time,
        subgraph_type="bidirectional",
        temporal_strategy=cfg.train.temporal_strategy,
        num_workers=cfg.train.num_workers,
        persistent_workers=cfg.train.num_workers > 0,
    )
    if same_cutoff and shuffle:
        batch_sampler = SameCutoffBatchSampler(time, cfg.train.batch_size, shuffle=True, seed=cfg.seed,
                                               drop_last=True, locality_key=locality_key)
        loader = NeighborLoader(data, batch_sampler=batch_sampler, **common)
    else:
        loader = NeighborLoader(data, batch_size=cfg.train.batch_size, shuffle=shuffle, **common)
    return loader, table_input


def set_loader_epoch(loader, epoch: int) -> None:
    if isinstance(loader.batch_sampler, SameCutoffBatchSampler):
        loader.batch_sampler.set_epoch(epoch)


def unpermute(pred: np.ndarray, perm: torch.Tensor) -> np.ndarray:
    """Predictions computed in the order `perm` -> table order."""
    out = np.empty_like(pred)
    out[perm.numpy()] = pred
    return out


def save_test_ap(log_dir, run, task, pred, metrics, tag: str = "best-test-ap"):
    """Per-user test AP for paired bootstrap intervals; never fails the run."""
    try:
        from basejepa.rec_metrics import per_user_ap
        table = task.get_table("test", mask_input_cols=False)
        ap = per_user_ap(table.df[task.dst_entity_col].tolist(), pred)
        np.save(os.path.join(log_dir, f"run{run + 1}-{tag}.npy"), ap)
        if not np.isclose(ap.mean(), metrics[TUNE_METRIC], rtol=0, atol=1e-9):
            print(f"WARNING: mean per-user AP {ap.mean():.6f} != test MAP {metrics[TUNE_METRIC]:.6f}")
    except Exception as e:  # noqa: BLE001 - a diagnostic must not lose a finished run
        print(f"WARNING: per-user test AP not saved: {e!r}")

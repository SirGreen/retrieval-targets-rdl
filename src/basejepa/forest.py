"""Linked forest: merge the copies of a shared row across the trees of a mini-batch.

The temporal neighbour sampler builds one disjoint tree per seed, so an article bought by two seed
customers appears twice, once in each tree, and no message can pass between the two customers.
`link_forest` turns the batch into a forest whose trees are linked: all copies of the same row
(same global id `n_id`) of the given node types become a single node.

Leakage rule: only link batches whose seeds share the cutoff t (see `basejepa.batching`). Apply the
function to the context view and, separately, to the target view; it takes one batch and can never
create an edge between the two views.

After linking, a merged node belongs to several trees, so its node store has no `batch` vector any
more. Instead it carries the incidence list of the original copies:

    link_seed[j]   seed (tree) index of copy j
    link_index[j]  index of the merged node that copy j became

`node_seed_index` returns this (seed, node) incidence for linked and unlinked stores alike.
"""
from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

_SEED_KEYS = ("batch_size", "seed_time", "input_id")
_DROP_KEYS = ("batch", "num_sampled_nodes")


def _first_occurrence(inv: Tensor, num_unique: int) -> Tensor:
    """Index of the first copy of every unique value (`inv` from `torch.unique(return_inverse)`)."""
    n = inv.numel()
    first = torch.full((num_unique,), n, dtype=torch.long, device=inv.device)
    return first.scatter_reduce(0, inv, torch.arange(n, device=inv.device), reduce="amin", include_self=True)


def assert_single_cutoff(batch: HeteroData, root: str) -> None:
    """Leakage guard: the trees of a batch may only be linked if all seeds share the cutoff t."""
    seed_time = batch[root].seed_time
    if seed_time.numel() > 0 and not bool((seed_time == seed_time[0]).all()):
        raise ValueError("linking a batch with different cutoffs would leak future rows between trees; "
                         "use same-cutoff batches (basejepa.batching.SameCutoffBatchSampler)")


def link_forest(batch: HeteroData, types: Sequence[str] = ("article",)) -> HeteroData:
    """Merge duplicate nodes of `types` (same `n_id`) across the trees of `batch`.

    One copy of the node features is kept, edge indices are remapped, and no edge is added or
    removed. Pure tensor operations: runs on the device of the batch. The batch is modified in place
    and returned. Seed (root) node types and node types with timestamps (fact rows, which belong to
    exactly one tree) are never merged.
    """
    for node_type in types:
        if node_type not in batch.node_types:
            continue
        store = batch[node_type]
        if "batch_size" in store:
            raise ValueError(f"'{node_type}' is the seed node type; seeds are never merged")
        if "time" in store:
            raise ValueError(f"'{node_type}' holds fact rows; fact rows belong to one tree and are never merged")
        if "link_index" in store:
            raise ValueError(f"'{node_type}' is already linked")
        n_id = store.n_id
        num_copies = n_id.numel()
        uniq, inv = torch.unique(n_id, return_inverse=True)
        first = _first_occurrence(inv, uniq.numel())
        link_seed = store.batch.clone() if "batch" in store else None

        for key in list(store.keys()):
            if key in _SEED_KEYS:
                continue
            if key in _DROP_KEYS:
                del store[key]
                continue
            value = store[key]
            if isinstance(value, Tensor) and value.dim() > 0 and value.size(0) == num_copies:
                store[key] = value[first]
            elif hasattr(value, "num_rows") and value.num_rows == num_copies:   # torch_frame.TensorFrame
                store[key] = value[first]
        store.link_index = inv
        if link_seed is not None:
            store.link_seed = link_seed

        for edge_type in batch.edge_types:
            src, _, dst = edge_type
            if src != node_type and dst != node_type:
                continue
            edge_store = batch[edge_type]
            edge_index = edge_store.edge_index
            row = inv[edge_index[0]] if src == node_type else edge_index[0]
            col = inv[edge_index[1]] if dst == node_type else edge_index[1]
            edge_store.edge_index = torch.stack([row, col], dim=0)
            if "num_sampled_edges" in edge_store:
                del edge_store["num_sampled_edges"]
    return batch


def node_seed_index(store) -> Tuple[Tensor, Tensor]:
    """(seed index, node index) of every (tree, node) incidence of a node store.

    Unlinked store: one incidence per node. Linked store: one per original copy.
    """
    if "link_index" in store:
        return store.link_seed, store.link_index
    return store.batch, torch.arange(store.batch.numel(), device=store.batch.device)


@torch.no_grad()
def sharing_stats(batch: HeteroData, root: str, node_type: str = "article") -> Dict[str, float]:
    """How much an (unlinked) disjoint batch would be linked by merging `node_type`.

    copies            number of `node_type` nodes before merging (one per tree and row)
    distinct          number of distinct rows
    shared_node_rate  share of distinct rows that occur in at least two trees
    shared_copy_rate  share of copies whose row occurs in at least two trees
    linked_seed_rate  share of seeds whose tree shares at least one row with another tree
    linked_seed_rate_nonempty  the same, among seeds whose tree holds at least one such row
    """
    store = batch[node_type]
    batch_size = int(batch[root].batch_size)
    n_id, seed = store.n_id, store.batch
    out = {"copies": float(n_id.numel()), "distinct": 0.0, "shared_node_rate": 0.0, "shared_copy_rate": 0.0,
           "linked_seed_rate": 0.0, "linked_seed_rate_nonempty": 0.0, "seeds_with_nodes": 0.0}
    if n_id.numel() == 0:
        return out
    uniq, inv, counts = torch.unique(n_id, return_inverse=True, return_counts=True)
    # A row is sampled at most once per tree, so its count equals the number of trees it occurs in.
    shared_copy = counts[inv] >= 2
    linked = torch.zeros(batch_size, dtype=torch.bool, device=n_id.device)
    linked[seed[shared_copy]] = True
    has_nodes = torch.zeros(batch_size, dtype=torch.bool, device=n_id.device)
    has_nodes[seed] = True
    out.update({
        "distinct": float(uniq.numel()),
        "shared_node_rate": float((counts >= 2).float().mean()),
        "shared_copy_rate": float(shared_copy.float().mean()),
        "linked_seed_rate": float(linked.float().mean()),
        "linked_seed_rate_nonempty": float(linked.sum() / has_nodes.sum().clamp(min=1)),
        "seeds_with_nodes": float(has_nodes.sum()),
    })
    return out

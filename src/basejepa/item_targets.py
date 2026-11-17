"""Item-level targets.

The pooled objective predicts one vector per node type: the mean of the target-encoder states of the
next-window rows. Which articles are bought is averaged away. Here every next-window article keeps
its own target state and the context embedding has to retrieve it:

    P_i     next-window article nodes of seed i (the seed's articles in the target view)
    C       candidates: all distinct articles in the batch's target view (deduplicated by n_id)
    h_c     target-encoder state of candidate c (no gradient)
    q_i     = g_item(z_ctx_i)

    L_item  = mean_{i: P_i != {}}  -(1/|P_i|) sum_{p in P_i}
                  log  exp(sim(q_i, h_p)/tau) / sum_{c in C \\ (P_i \\ {p})} exp(sim(q_i, h_c)/tau)

sim is the cosine similarity; the other positives of the same seed are left out of the denominator.

Candidates. In a linked target view every article is one node, so its state is the candidate. In an
unlinked view an article bought by several seeds has one copy per tree; the copies are averaged
into one candidate, so that the candidate set is the same set of distinct articles in both cases
and an article never appears as a negative of a seed that bought it.
"""
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from basejepa.forest import node_seed_index


class ItemQueryHead(nn.Module):
    """g_item: 2-layer MLP of width 2d, z_ctx -> q."""

    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.LayerNorm(2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, z_ctx: Tensor) -> Tensor:
        return self.mlp(z_ctx)


def item_candidates(h: Tensor, store) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Candidate states of a target view and the (seed, candidate) positives.

    Args:
        h: target-encoder states of the article nodes of the view, [num_nodes, d].
        store: the article node store of the view (linked or unlinked).

    Returns:
        cand [C, d], cand_n_id [C], pair_seed [P], pair_cand [P]: candidate c has global id
        cand_n_id[c]; seed pair_seed[j] has candidate pair_cand[j] in its next window.
    """
    pair_seed, pair_node = node_seed_index(store)
    if "link_index" in store:                       # linked view: nodes are already distinct
        return h, store.n_id, pair_seed, pair_node
    uniq, inv = torch.unique(store.n_id, return_inverse=True)
    total = torch.zeros(uniq.numel(), h.size(-1), device=h.device, dtype=h.dtype)
    total.index_add_(0, inv, h)
    count = torch.zeros(uniq.numel(), device=h.device, dtype=h.dtype)
    count.index_add_(0, inv, torch.ones_like(inv, dtype=h.dtype))
    cand = total / count.clamp(min=1).unsqueeze(-1)
    return cand, uniq, pair_seed, inv[pair_node]


def item_level_loss(
    q: Tensor,
    cand: Tensor,
    pair_seed: Tensor,
    pair_cand: Tensor,
    tau: float = 0.1,
    stop_grad: bool = True,
) -> Dict[str, Tensor]:
    """L_item for one batch.

    Args:
        q: queries, [batch_size, d].
        cand: candidate states, [C, d].
        pair_seed, pair_cand: positives as (seed index, candidate index) pairs, [P] each.
        tau: temperature tau_c.
        stop_grad: detach the candidates (always True with an EMA target encoder).

    Returns a dict with `loss` (0 with a gradient path if the batch has no positive) and logs:
    `item_seeds` (seeds with a non-empty window), `item_pos` (number of positives), `item_cands`
    (number of candidates), `item_acc` (share of positives ranked above every negative of their seed).
    """
    zero = q.sum() * 0.0
    logs = {
        "item_seeds": torch.zeros((), device=q.device),
        "item_pos": torch.tensor(float(pair_seed.numel()), device=q.device),
        "item_cands": torch.tensor(float(cand.size(0)), device=q.device),
        "item_acc": torch.zeros((), device=q.device),
    }
    if pair_seed.numel() == 0:
        return {"loss": zero, "item_loss": zero.detach(), **logs}
    if stop_grad:
        cand = cand.detach()
    logits = F.normalize(q, dim=-1) @ F.normalize(cand, dim=-1).t() / tau          # [B, C]
    pos = torch.zeros_like(logits, dtype=torch.bool)
    pos[pair_seed, pair_cand] = True
    # log-sum-exp over the negatives of each seed (-inf if every candidate is a positive of the seed)
    neg_lse = torch.logsumexp(logits.masked_fill(pos, float("-inf")), dim=1)       # [B]
    pos_logit = logits[pair_seed, pair_cand]                                       # [P]
    loss_pair = torch.logaddexp(pos_logit, neg_lse[pair_seed]) - pos_logit         # [P]
    # mean over the positives of a seed, then over the seeds with a non-empty window
    batch_size = q.size(0)
    n_pos = torch.zeros(batch_size, device=q.device, dtype=loss_pair.dtype)
    n_pos.index_add_(0, pair_seed, torch.ones_like(loss_pair))
    per_seed = torch.zeros(batch_size, device=q.device, dtype=loss_pair.dtype)
    per_seed.index_add_(0, pair_seed, loss_pair)
    has = n_pos > 0
    loss = (per_seed[has] / n_pos[has]).mean()
    with torch.no_grad():
        logs["item_seeds"] = has.sum().float()
        neg_max = logits.masked_fill(pos, float("-inf")).max(dim=1).values
        logs["item_acc"] = (pos_logit > neg_max[pair_seed]).float().mean()
    return {"loss": loss, "item_loss": loss.detach(), **logs}

"""Sampled softmax for the two-tower recommendation head.

For seed i with positives P_i and uniformly sampled negatives N (shared by the batch):

    L = mean_i -(1/|P_i|) sum_{p in P_i} log exp(s_ip) / (exp(s_ip) + sum_{n in N \\ P_i} exp(s_in))

Only the uniform sample serves as negatives. The positives of other seeds are not used as negatives,
because they are drawn in proportion to popularity and would penalise popular articles.
"""
import torch
from torch import Tensor


def sampled_softmax_loss(logits: Tensor, pair_seed: Tensor, pair_cand: Tensor, is_negative: Tensor) -> Tensor:
    """
    Args:
        logits: [batch_size, C] scores of every seed for every candidate.
        pair_seed, pair_cand: positives as (seed index, candidate index) pairs, [P] each.
        is_negative: [C] bool, True for candidates that belong to the uniform negative sample.
    """
    pos = torch.zeros_like(logits, dtype=torch.bool)
    pos[pair_seed, pair_cand] = True
    neg_mask = is_negative.unsqueeze(0) & ~pos
    neg_lse = torch.logsumexp(logits.masked_fill(~neg_mask, float("-inf")), dim=1)      # [B]
    pos_logit = logits[pair_seed, pair_cand]
    loss_pair = torch.logaddexp(pos_logit, neg_lse[pair_seed]) - pos_logit
    batch_size = logits.size(0)
    n_pos = torch.zeros(batch_size, device=logits.device, dtype=loss_pair.dtype)
    n_pos.index_add_(0, pair_seed, torch.ones_like(loss_pair))
    per_seed = torch.zeros(batch_size, device=logits.device, dtype=loss_pair.dtype)
    per_seed.index_add_(0, pair_seed, loss_pair)
    has = n_pos > 0
    return (per_seed[has] / n_pos[has]).mean()

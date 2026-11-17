"""Item-level loss (synthetic data, no database needed)."""
import math

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from basejepa.forest import link_forest
from basejepa.item_targets import item_candidates, item_level_loss


def _brute_force(q, cand, pairs, tau):
    """Direct transcription of the item-level loss formula."""
    qn, cn = F.normalize(q, dim=-1), F.normalize(cand, dim=-1)
    sim = (qn @ cn.t() / tau).tolist()
    positives = {}
    for i, c in pairs:
        positives.setdefault(i, []).append(c)
    per_seed = []
    for i, pos in positives.items():
        terms = []
        for p in pos:
            denom = sum(math.exp(sim[i][c]) for c in range(cand.size(0)) if c == p or c not in pos)
            terms.append(-math.log(math.exp(sim[i][p]) / denom))
        per_seed.append(sum(terms) / len(terms))
    return sum(per_seed) / len(per_seed)


def test_loss_matches_the_formula():
    torch.manual_seed(0)
    q, cand = torch.randn(5, 8), torch.randn(7, 8)
    pairs = [(0, 1), (0, 4), (2, 4), (3, 0), (3, 1), (3, 6)]     # seeds 1 and 4 have empty windows
    ps = torch.tensor([p[0] for p in pairs])
    pc = torch.tensor([p[1] for p in pairs])
    out = item_level_loss(q, cand, ps, pc, tau=0.2)
    assert abs(float(out["loss"]) - _brute_force(q, cand, pairs, 0.2)) < 1e-5
    assert float(out["item_seeds"]) == 3 and float(out["item_pos"]) == 6 and float(out["item_cands"]) == 7


def test_other_positives_of_a_seed_are_not_negatives():
    torch.manual_seed(1)
    q, cand = torch.randn(1, 8), torch.randn(4, 8)
    ps, pc = torch.tensor([0, 0]), torch.tensor([0, 1])
    # the term of positive 0 must not depend on the state of positive 1, only on the negatives 2 and 3
    logits = F.normalize(q, dim=-1) @ F.normalize(cand, dim=-1).t() / 0.1
    term0 = -torch.log(logits[0, 0].exp() / (logits[0, 0].exp() + logits[0, 2].exp() + logits[0, 3].exp()))
    term1 = -torch.log(logits[0, 1].exp() / (logits[0, 1].exp() + logits[0, 2].exp() + logits[0, 3].exp()))
    out = item_level_loss(q, cand, ps, pc, tau=0.1)
    assert torch.allclose(out["loss"], (term0 + term1) / 2, atol=1e-5)


def test_targets_get_no_gradient_and_queries_do():
    torch.manual_seed(2)
    q = torch.randn(3, 8, requires_grad=True)
    cand = torch.randn(5, 8, requires_grad=True)
    out = item_level_loss(q, cand, torch.tensor([0, 2]), torch.tensor([1, 3]), tau=0.1)
    out["loss"].backward()
    assert cand.grad is None, "candidates are stop-gradient targets"
    assert q.grad is not None and q.grad[0].abs().sum() > 0 and q.grad[2].abs().sum() > 0
    assert q.grad[1].abs().sum() == 0, "a seed with an empty window does not contribute"


def test_batch_without_positives_gives_zero_loss_with_a_graph():
    q = torch.randn(3, 8, requires_grad=True)
    empty = torch.zeros(0, dtype=torch.long)
    out = item_level_loss(q, torch.randn(0, 8), empty, empty)
    assert float(out["loss"]) == 0.0
    out["loss"].backward()      # must not raise


def _view():
    """Target view with 3 seeds; article 100 is bought by seeds 0 and 1, article 101 by seeds 0 and 2."""
    view = HeteroData()
    view["customer"].n_id = torch.tensor([10, 11, 12])
    view["customer"].batch_size = 3
    view["article"].n_id = torch.tensor([100, 101, 100, 102, 101])
    view["article"].batch = torch.tensor([0, 0, 1, 1, 2])
    view["transactions"].n_id = torch.arange(5)
    view["transactions"].batch = torch.tensor([0, 0, 1, 1, 2])
    view["transactions"].time = torch.arange(5)
    view["transactions", "f2p_article_id", "article"].edge_index = torch.stack([torch.arange(5), torch.arange(5)])
    view["article", "rev_f2p_article_id", "transactions"].edge_index = torch.stack([torch.arange(5), torch.arange(5)])
    return view


def test_candidates_are_distinct_articles_in_both_views():
    torch.manual_seed(3)
    h = torch.randn(5, 4)
    view = _view()
    cand, cand_n_id, pair_seed, pair_cand = item_candidates(h, view["article"])
    assert cand_n_id.tolist() == [100, 101, 102]
    assert torch.allclose(cand[0], (h[0] + h[2]) / 2)          # copies of article 100 are averaged
    assert torch.allclose(cand[1], (h[1] + h[4]) / 2)
    assert torch.allclose(cand[2], h[3])
    got = sorted(zip(pair_seed.tolist(), cand_n_id[pair_cand].tolist()))
    assert got == [(0, 100), (0, 101), (1, 100), (1, 102), (2, 101)]

    linked = link_forest(_view())
    h_linked = torch.randn(3, 4)
    cand, cand_n_id, pair_seed, pair_cand = item_candidates(h_linked, linked["article"])
    assert cand is h_linked and cand_n_id.tolist() == [100, 101, 102]
    got = sorted(zip(pair_seed.tolist(), cand_n_id[pair_cand].tolist()))
    assert got == [(0, 100), (0, 101), (1, 100), (1, 102), (2, 101)]

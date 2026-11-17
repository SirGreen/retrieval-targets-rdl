"""Linked forest: merge correctness (synthetic), the depth argument and the leakage rules (rel-hm).

Leakage rules checked here:
  2. linking only between trees with the same cutoff t; fact rows of a linked context batch have
     ts <= t, fact rows of a linked target view have t < ts <= t + Δ;
  3. no edge between the context view and the target view; targets carry no gradient.
"""
import copy

import pytest
import torch
from torch_geometric.data import HeteroData

from basejepa.forest import assert_single_cutoff, link_forest, node_seed_index, sharing_stats
from basejepa.target_view import make_target_view, pool_targets

ROOT = "customer"


# ----------------------------------------------------------------------------- synthetic
def _batch():
    """Three disjoint trees. Article 100 is in trees 0 and 1, article 101 in trees 0 and 2."""
    b = HeteroData()
    b[ROOT].n_id = torch.tensor([10, 11, 12])
    b[ROOT].batch = torch.tensor([0, 1, 2])
    b[ROOT].batch_size = 3
    b[ROOT].seed_time = torch.tensor([50, 50, 50])
    b["transactions"].n_id = torch.tensor([0, 1, 2, 3, 4, 5])
    b["transactions"].batch = torch.tensor([0, 0, 0, 1, 1, 2])
    b["transactions"].time = torch.tensor([1, 2, 3, 4, 5, 6])
    b["article"].n_id = torch.tensor([100, 101, 100, 102, 101])
    b["article"].batch = torch.tensor([0, 0, 1, 1, 2])
    b["article"].x = torch.tensor([[1.0], [2.0], [1.0], [3.0], [2.0]])
    # transaction -> article copy (two transactions of tree 0 buy article 100)
    t2a = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 0, 2, 3, 4]])
    b["transactions", "f2p_article_id", "article"].edge_index = t2a
    b["article", "rev_f2p_article_id", "transactions"].edge_index = t2a.flip(0)
    t2c = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 2]])
    b["transactions", "f2p_customer_id", ROOT].edge_index = t2c
    b[ROOT, "rev_f2p_customer_id", "transactions"].edge_index = t2c.flip(0)
    return b


def test_merge_keeps_one_node_per_article_and_remaps_edges():
    before = _batch()
    after = link_forest(_batch())
    art = after["article"]
    assert art.n_id.tolist() == [100, 101, 102]
    assert art.x.view(-1).tolist() == [1.0, 2.0, 3.0]           # one copy of the features
    assert "batch" not in art                                    # a merged node has no single tree
    for et in [("transactions", "f2p_article_id", "article"), ("article", "rev_f2p_article_id", "transactions")]:
        e0, e1 = before[et].edge_index, after[et].edge_index
        assert e0.shape == e1.shape                              # no edge added or removed
        a_col = 1 if et[2] == "article" else 0
        assert torch.equal(before["article"].n_id[e0[a_col]], art.n_id[e1[a_col]])   # same article row
        assert torch.equal(e0[1 - a_col], e1[1 - a_col])        # transaction end untouched
    # other node and edge types are untouched
    assert torch.equal(after["transactions"].batch, before["transactions"].batch)
    assert torch.equal(after["transactions", "f2p_customer_id", ROOT].edge_index,
                       before["transactions", "f2p_customer_id", ROOT].edge_index)
    # the (tree, article) incidence is preserved
    seed, node = node_seed_index(art)
    got = sorted(zip(seed.tolist(), art.n_id[node].tolist()))
    want = sorted(zip(before["article"].batch.tolist(), before["article"].n_id.tolist()))
    assert got == want


def test_merged_article_connects_the_trees():
    after = link_forest(_batch())
    ei = after["transactions", "f2p_article_id", "article"].edge_index
    trees = {a: set(after["transactions"].batch[ei[0][ei[1] == a]].tolist()) for a in range(3)}
    assert trees == {0: {0, 1}, 1: {0, 2}, 2: {1}}


def test_seed_and_fact_types_are_never_merged():
    with pytest.raises(ValueError):
        link_forest(_batch(), types=(ROOT,))
    with pytest.raises(ValueError):
        link_forest(_batch(), types=("transactions",))
    with pytest.raises(ValueError):
        link_forest(link_forest(_batch()))                       # already linked


def test_mixed_cutoffs_are_rejected():
    b = _batch()
    assert_single_cutoff(b, ROOT)
    b[ROOT].seed_time = torch.tensor([50, 50, 57])
    with pytest.raises(ValueError):
        assert_single_cutoff(b, ROOT)


def test_sharing_stats_on_the_toy_batch():
    st = sharing_stats(_batch(), ROOT)
    assert st["copies"] == 5 and st["distinct"] == 3
    assert abs(st["shared_node_rate"] - 2 / 3) < 1e-6
    assert abs(st["shared_copy_rate"] - 4 / 5) < 1e-6
    assert st["linked_seed_rate"] == 1.0


def test_pooled_targets_of_a_linked_view():
    b = link_forest(_batch())
    h = {"article": torch.tensor([[1.0], [2.0], [3.0]]), "transactions": torch.arange(6.0).view(-1, 1)}
    means, counts = pool_targets(h, b, ROOT, ["article", "transactions"])
    assert counts["article"].tolist() == [2.0, 2.0, 1.0]
    assert means["article"].view(-1).tolist() == [1.5, 2.0, 2.0]   # seed 0: {100,101}; 1: {100,102}; 2: {101}
    assert counts["transactions"].tolist() == [3.0, 2.0, 1.0]


# ----------------------------------------------------------------------------- rel-hm
N_BATCHES = 2
BATCH_SIZE = 256


@pytest.fixture(scope="module")
def same_cutoff_batches(user_data):
    from src.helpers.basejepa_train_helper import get_paired_loaders

    cfg, data_dict = user_data
    cfg = copy.deepcopy(cfg)
    cfg.train.batch_size = BATCH_SIZE
    cfg.jepa.same_cutoff = True
    loaders, delta = get_paired_loaders(cfg, data_dict)
    pairs = []
    for i, (ctx, tgt) in enumerate(zip(*loaders["train"])):
        pairs.append((ctx, tgt))
        if i + 1 == N_BATCHES:
            break
    return cfg, data_dict, pairs, delta


def test_pretraining_pairs_are_unique(user_data):
    """A (customer, t) pair occurs once, so a same-cutoff batch never holds a customer twice."""
    _, data_dict = user_data
    df = data_dict["train_table"].df
    assert not df.duplicated(["customer_id", "timestamp"]).any()


def test_same_cutoff_batches_have_one_seed_time(same_cutoff_batches):
    _, _, pairs, delta = same_cutoff_batches
    for ctx, tgt in pairs:
        assert ctx[ROOT].seed_time.unique().numel() == 1
        assert torch.equal(tgt[ROOT].seed_time, ctx[ROOT].seed_time + delta)
        assert torch.equal(ctx[ROOT].n_id[:BATCH_SIZE], tgt[ROOT].n_id[:BATCH_SIZE])
        assert ctx[ROOT].n_id[:BATCH_SIZE].unique().numel() == BATCH_SIZE


def test_linked_views_respect_the_time_windows(same_cutoff_batches):
    _, _, pairs, delta = same_cutoff_batches
    for ctx, tgt in pairs:
        t = int(ctx[ROOT].seed_time[0])
        linked = link_forest(ctx.clone())
        assert linked["article"].n_id.unique().numel() == linked["article"].num_nodes
        assert (linked["transactions"].time <= t).all(), "context holds a row after the cutoff"
        view, _ = make_target_view(tgt.clone(), ROOT, delta)
        view = link_forest(view)
        tx = view["transactions"].time
        assert ((tx > t) & (tx <= t + delta)).all(), "target view holds a row outside (t, t + Δ]"
        # every article of the linked target view is bought in the window by a seed of the batch
        ei = view["transactions", "f2p_article_id", "article"].edge_index
        hit = torch.zeros(view["article"].num_nodes, dtype=torch.bool)
        hit[ei[1]] = True
        assert hit.all()
        # seed nodes stay isolated in the target view
        for (src, _, dst), e in view.edge_index_dict.items():
            if src == ROOT:
                assert (e[0] >= BATCH_SIZE).all()
            if dst == ROOT:
                assert (e[1] >= BATCH_SIZE).all()


def test_linking_preserves_per_seed_counts(same_cutoff_batches):
    _, _, pairs, delta = same_cutoff_batches
    for _, tgt in pairs:
        plain, _ = make_target_view(tgt.clone(), ROOT, delta)
        linked = link_forest(make_target_view(tgt.clone(), ROOT, delta)[0])
        for k in ("article", "transactions"):
            h_plain = {k: torch.ones(plain[k].num_nodes, 1)}
            h_linked = {k: torch.ones(linked[k].num_nodes, 1)}
            _, c0 = pool_targets(h_plain, plain, ROOT, [k])
            _, c1 = pool_targets(h_linked, linked, ROOT, [k])
            assert torch.equal(c0[k], c1[k])


def _model(cfg, data_dict, layers, link, item=False):
    from src.helpers.basejepa_train_helper import build_model

    cfg = copy.deepcopy(cfg)
    cfg.model.gnn_layers = layers
    cfg.jepa.link_types = ["article"] if link else []
    if item:
        cfg.jepa.item_type = "article"
        cfg.model.shallow_list = ["article"]
    torch.manual_seed(0)
    return build_model(cfg, data_dict).eval()


@torch.no_grad()
def _z(model, batch, link):
    from src.models.basejepa import encode

    batch = batch.clone()
    if link:
        batch = link_forest(batch)
    return encode(model.context_modules(), batch, ROOT)[ROOT][:BATCH_SIZE]


def test_depth_argument(same_cutoff_batches):
    """Depth 2: merging cannot change z_ctx. Depth 3: it changes z_ctx exactly for the seeds that
    share an article with another seed."""
    cfg, data_dict, pairs, _ = same_cutoff_batches
    ctx = pairs[0][0]
    art = ctx["article"]
    _, inv, counts = torch.unique(art.n_id, return_inverse=True, return_counts=True)
    linked_seed = torch.zeros(BATCH_SIZE, dtype=torch.bool)
    linked_seed[art.batch[counts[inv] >= 2]] = True
    assert linked_seed.any() and not linked_seed.all(), "the test batch needs linked and unlinked seeds"

    m2 = _model(cfg, data_dict, layers=2, link=False)
    assert len(m2.gnn.convs) == 2
    assert torch.allclose(_z(m2, ctx, False), _z(m2, ctx, True), atol=1e-5)

    m3 = _model(cfg, data_dict, layers=3, link=False)
    assert len(m3.gnn.convs) == 3
    z_plain, z_link = _z(m3, ctx, False), _z(m3, ctx, True)
    diff = (z_plain - z_link).abs().max(dim=1).values
    assert torch.allclose(z_plain[~linked_seed], z_link[~linked_seed], atol=1e-5)
    assert (diff[linked_seed] > 1e-4).float().mean() > 0.9, "linked seeds should see the other trees at depth 3"


def test_context_embedding_does_not_depend_on_the_target_view(same_cutoff_batches):
    """No edge joins the two views: swapping the target batch leaves z_ctx untouched, and the loss
    sends no gradient into the target encoder or the candidates."""
    cfg, data_dict, pairs, delta = same_cutoff_batches
    (ctx_a, tgt_a), (_, tgt_b) = pairs
    model = _model(cfg, data_dict, layers=3, link=True, item=True)
    tgt_b = tgt_b.clone()
    tgt_b[ROOT].seed_time = tgt_a[ROOT].seed_time.clone()      # same cutoff, other seeds' windows
    with torch.no_grad():
        z_a = model(ctx_a.clone(), tgt_a.clone(), ROOT, delta)["z_ctx"]
        z_b = model(ctx_a.clone(), tgt_b, ROOT, delta)["z_ctx"]
    assert torch.equal(z_a, z_b)

    out = model(ctx_a.clone(), tgt_a.clone(), ROOT, delta)
    assert not out["item"]["cand"].requires_grad
    assert all(not v.requires_grad for v in out["targets"].values())
    assert all(not p.requires_grad for p in model.target.parameters())


def test_model_refuses_to_link_mixed_cutoffs(same_cutoff_batches):
    cfg, data_dict, pairs, delta = same_cutoff_batches
    ctx, tgt = pairs[0][0].clone(), pairs[0][1].clone()
    ctx[ROOT].seed_time[0] -= 7 * 24 * 3600
    model = _model(cfg, data_dict, layers=3, link=True)
    with pytest.raises(ValueError):
        model(ctx, tgt, ROOT, delta)

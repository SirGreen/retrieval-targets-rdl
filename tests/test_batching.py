"""Same-cutoff batch sampler (synthetic data, no database needed)."""
import torch

from basejepa.batching import SameCutoffBatchSampler


def _times(seed=0):
    gen = torch.Generator().manual_seed(seed)
    sizes = [37, 5, 64, 100, 1]
    times = torch.cat([torch.full((n,), 1000 * (i + 1)) for i, n in enumerate(sizes)])
    return times[torch.randperm(times.numel(), generator=gen)], sizes


def test_every_batch_has_one_cutoff_and_all_rows_are_covered():
    times, sizes = _times()
    for shuffle in (False, True):
        sampler = SameCutoffBatchSampler(times, batch_size=16, shuffle=shuffle, seed=7)
        batches = list(sampler)
        assert len(batches) == len(sampler) == sum((n + 15) // 16 for n in sizes)
        seen = torch.cat([torch.tensor(b) for b in batches])
        assert torch.equal(torch.sort(seen).values, torch.arange(times.numel()))
        for b in batches:
            assert times[b].unique().numel() == 1, "a batch mixes cutoffs"
            assert len(b) <= 16


def test_drop_last_keeps_only_full_batches():
    times, sizes = _times()
    sampler = SameCutoffBatchSampler(times, batch_size=16, shuffle=True, seed=7, drop_last=True)
    batches = list(sampler)
    assert len(batches) == len(sampler) == sum(n // 16 for n in sizes)
    assert all(len(b) == 16 for b in batches)


def test_two_samplers_with_the_same_seed_and_epoch_are_paired():
    times, _ = _times()
    a = SameCutoffBatchSampler(times, batch_size=16, shuffle=True, seed=3)
    b = SameCutoffBatchSampler(times, batch_size=16, shuffle=True, seed=3)
    for epoch in (0, 1, 5):
        a.set_epoch(epoch)
        b.set_epoch(epoch)
        assert list(a) == list(b)
    a.set_epoch(0)
    first = list(a)
    a.set_epoch(1)
    assert list(a) != first, "epochs must be reshuffled"


def test_batches_are_shuffled_across_cutoffs():
    times, _ = _times()
    sampler = SameCutoffBatchSampler(times, batch_size=8, shuffle=True, seed=1)
    order = [int(times[b[0]]) for b in sampler]
    assert order != sorted(order)


def test_locality_key_keeps_equal_keys_together():
    gen = torch.Generator().manual_seed(0)
    times = torch.zeros(400, dtype=torch.long)
    key = torch.randint(0, 20, (400,), generator=gen)
    sampler = SameCutoffBatchSampler(times, batch_size=40, shuffle=True, seed=0, locality_key=key)
    rows = [i for b in sampler.groups for i in sampler._order_group(b, torch.Generator().manual_seed(0)).tolist()]
    keys = key[rows].tolist()
    # every key forms one contiguous run
    runs = sum(1 for i in range(len(keys)) if i == 0 or keys[i] != keys[i - 1])
    assert runs == key.unique().numel()
    seen = torch.cat([torch.tensor(b) for b in sampler])
    assert torch.equal(torch.sort(seen).values, torch.arange(400))

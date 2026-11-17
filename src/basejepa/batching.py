"""Same-cutoff mini-batches.

Linking the trees of a batch is only leak-free if all trees share the cutoff t (a fact row that is
"past" for one seed could be "future" for a seed with an earlier cutoff). `SameCutoffBatchSampler`
therefore draws every batch from a single cutoff date:

  1. group the (entity, t) rows by t;
  2. shuffle inside each group (optionally after a locality sort, see below) and cut it into batches;
  3. shuffle the batches across groups.

Two samplers built with the same arguments and the same epoch yield identical batches, which is how
the context and the target loader of the predictive objective stay paired.

Locality batching (optional): `locality_key[i]` is a per-row integer (for example the id of the
row's most recent article). Rows of one cutoff are ordered by a random permutation of the key
values, so rows with equal keys land in the same or in neighbouring batches while the order of the
keys, and of rows within a key, is still random in every epoch.
"""
from typing import Iterator, List, Optional

import torch
from torch import Tensor


class SameCutoffBatchSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        times: Tensor,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        locality_key: Optional[Tensor] = None,
    ):
        times = torch.as_tensor(times).view(-1)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0
        self.locality_key = None if locality_key is None else torch.as_tensor(locality_key).view(-1)
        if self.locality_key is not None:
            assert self.locality_key.numel() == times.numel()
        # Row indices of every cutoff, cutoffs in increasing order.
        order = torch.argsort(times, stable=True)
        _, counts = torch.unique_consecutive(times[order], return_counts=True)
        self.groups: List[Tensor] = list(torch.split(order, counts.tolist()))
        self.times = times

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return sum(g.numel() // self.batch_size for g in self.groups)
        return sum((g.numel() + self.batch_size - 1) // self.batch_size for g in self.groups)

    def _order_group(self, group: Tensor, gen: torch.Generator) -> Tensor:
        group = group[torch.randperm(group.numel(), generator=gen)]
        if self.locality_key is None:
            return group
        keys = self.locality_key[group]
        uniq, inv = torch.unique(keys, return_inverse=True)
        rank = torch.randperm(uniq.numel(), generator=gen)[inv]     # random order of the key values
        return group[torch.argsort(rank, stable=True)]               # rows within a key stay shuffled

    def __iter__(self) -> Iterator[List[int]]:
        if not self.shuffle:
            for group in self.groups:
                for chunk in torch.split(group, self.batch_size):
                    if self.drop_last and chunk.numel() < self.batch_size:
                        continue
                    yield chunk.tolist()
            return
        gen = torch.Generator()
        gen.manual_seed(self.seed + self.epoch)
        batches: List[Tensor] = []
        for group in self.groups:
            for chunk in torch.split(self._order_group(group, gen), self.batch_size):
                if self.drop_last and chunk.numel() < self.batch_size:
                    continue
                batches.append(chunk)
        for i in torch.randperm(len(batches), generator=gen).tolist():
            yield batches[i].tolist()

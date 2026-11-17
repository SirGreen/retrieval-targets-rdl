"""Two-tower recommendation head on TVE's backbone.

    customer tower:  u = W_u f(G_{<=t}(v))[v]                    backbone output of the seed customer
    article tower:   w_a = W_a (enc_article(x_a) + id_emb(a))    attributes + ID embedding, no message passing
    score(v, a)   =  u . w_a                                     every article is scored

The article tower is the backbone's own input representation of an article row (the tabular encoder
of the article table plus the article ID embedding in `embedding_dict`), so all 105k articles can be
embedded in one pass and pretrained article encoders and ID embeddings are used directly. It differs
from RelBench's `gnn_link.py`, whose destination tower runs the GNN on a sampled subgraph of every
article; that costs three subgraph batches per step and one subgraph per article at evaluation.
The same backbone attribute names as `Baseline` are kept, so backbone checkpoints load unchanged.
"""
import torch
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.typing import NodeType

from src.models.baseline import Baseline


class TwoTower(Baseline):
    def __init__(self, *args, dst_table: NodeType, **kwargs):
        channels = kwargs["conv_kwargs"]["channels"]
        kwargs["out_channels"] = channels
        assert dst_table in kwargs.get("shallow_list", []), "the article tower needs ID embeddings (shallow_list)"
        super().__init__(*args, **kwargs)
        self.dst_table = dst_table
        self.dst_head = torch.nn.Linear(channels, channels)
        self.dst_head.reset_parameters()

    def src_embed(self, batch: HeteroData, src_table: NodeType) -> Tensor:
        """Customer tower: [batch_size, d]."""
        batch_size = batch[src_table].seed_time.size(0)
        return self.forward(batch, src_table)[:batch_size]

    def dst_embed(self, tf, n_id: Tensor) -> Tensor:
        """Article tower for the rows `tf` (a TensorFrame of the article table) with global ids `n_id`."""
        x = self.encoder.encoders[self.dst_table](tf) + self.embedding_dict[self.dst_table](n_id)
        return self.dst_head(x)

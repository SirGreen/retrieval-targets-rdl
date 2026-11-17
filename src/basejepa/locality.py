"""Locality keys for same-cutoff batches.

A key groups seeds that are likely to share articles, so that more trees of a batch get linked.
Keys are computed from rows at or before the cutoff t only: the composition of a batch must not
depend on anything after t.

    last_article       id of the customer's most recent article at or before t
    last_product_type  product type of that article
    last_product_code  product code of that article (colour variants of one product share it)

Customers without a purchase at or before t get the key -1 (their trees hold no article).
"""
import numpy as np
import pandas as pd
import torch

KINDS = ("none", "last_article", "last_product_type", "last_product_code")
_ARTICLE_COLUMN = {"last_product_type": "product_type_no", "last_product_code": "product_code"}


def locality_keys(rows: pd.DataFrame, transactions: pd.DataFrame, articles: pd.DataFrame, kind: str,
                  entity_col: str = "customer_id", time_col: str = "timestamp") -> torch.Tensor:
    """One integer key per row of `rows` (a pretraining or task table with a customer and a cutoff)."""
    if kind not in KINDS or kind == "none":
        raise ValueError(f"unknown locality key {kind!r}")
    left = pd.DataFrame({
        "row": np.arange(len(rows)),
        "customer_id": rows[entity_col].to_numpy(),
        "t": pd.to_datetime(rows[time_col]).to_numpy(),
    }).sort_values("t", kind="stable")
    right = transactions[["customer_id", "article_id", "t_dat"]].sort_values("t_dat", kind="stable")
    merged = pd.merge_asof(left, right, left_on="t", right_on="t_dat", by="customer_id",
                           direction="backward", allow_exact_matches=True)
    assert (merged["t_dat"].isna() | (merged["t_dat"] <= merged["t"])).all(), "locality key looks past the cutoff"
    key = merged["article_id"]
    if kind in _ARTICLE_COLUMN:
        col = articles.set_index("article_id")[_ARTICLE_COLUMN[kind]]
        codes, _ = pd.factorize(col)                      # any dtype -> integer codes
        key = key.map(pd.Series(codes, index=col.index))
    out = np.full(len(rows), -1, dtype=np.int64)
    out[merged["row"].to_numpy()] = key.fillna(-1).to_numpy(dtype=np.int64)
    return torch.from_numpy(out)

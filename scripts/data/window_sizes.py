"""How many distinct articles does a non-empty pretraining window hold?

The pooled article target of a pretraining pair (customer c, cutoff t) is the mean over the distinct
articles of c's window (t, t + 7 days] (one node per article in c's target tree). If the window has
exactly one distinct article, that mean IS the article's state and pooling hides nothing. This
script counts such windows among the non-empty pretraining pairs.

The non-empty pretraining pairs are rows of the user-item-purchase training table, whose labels are
exactly the distinct articles of the window (checked by scripts/data/label_overlap.py), so the
counts are read from that table. The test table gives the same shares for the test customers.

Run inside the environment from the TVE root:  python /workspace/scripts/data/window_sizes.py
Elsewhere: python scripts/data/window_sizes.py --tasks <dir with the task tables> --out <csv>
Writes results/raw/window_sizes.csv (split, metric, value). Needs only pandas and pyarrow, no GPU.
"""
import argparse
import csv
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def describe(sizes: np.ndarray) -> dict:
    """Statistics of the number of distinct articles per non-empty window."""
    out = {"windows": len(sizes), "articles_total": int(sizes.sum()),
           "articles_mean": round(float(sizes.mean()), 3), "articles_median": float(np.median(sizes))}
    for k in (1, 2, 3, 4):
        out[f"windows_with_{k}"] = int((sizes == k).sum())
        out[f"share_windows_with_{k}"] = round(float((sizes == k).mean()), 4)
    out["share_windows_with_5_or_more"] = round(float((sizes >= 5).mean()), 4)
    out["share_windows_with_2_or_more"] = round(float((sizes >= 2).mean()), 4)
    # share of all (window, article) positives that lie in windows with one article
    out["share_positives_in_windows_with_1"] = round(float((sizes == 1).sum() / sizes.sum()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/relbench/rel-hm/tasks")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "raw", "window_sizes.csv"))
    args = ap.parse_args()

    rec = pd.read_parquet(os.path.join(args.tasks, "user-item-purchase", "train.parquet"))
    rec["timestamp"] = pd.to_datetime(rec["timestamp"])
    rec["n"] = [len(np.unique(a)) for a in rec["article_id"]]
    assert (rec["n"] >= 1).all()
    pt = pd.read_parquet(os.path.join(args.tasks, "user-pt-tve-1-hop", "train.parquet"),
                         columns=["customer_id", "timestamp"])
    pt["timestamp"] = pd.to_datetime(pt["timestamp"])
    assert not pt.duplicated().any()
    m = pt.merge(rec[["customer_id", "timestamp", "n"]], on=["customer_id", "timestamp"], how="inner")
    test = pd.read_parquet(os.path.join(args.tasks, "user-item-purchase", "test.parquet"))

    rows = [("pretraining", "pairs", len(pt)), ("pretraining", "share_nonempty", round(len(m) / len(pt), 4))]
    rows += [("pretraining", k, v) for k, v in describe(m["n"].to_numpy()).items()]
    rows += [("test", k, v) for k, v in describe(np.array([len(np.unique(a)) for a in test["article_id"]])).items()]
    for r in rows:
        print(*r, flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "metric", "value"])
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Overlap of the item-level pretraining targets with the recommendation labels.

The item-level targets of a customer-root pretraining pair (customer c, cutoff t) are the articles
of c's transactions in (t, t + 7 days] (src/basejepa/target_view.py). This script checks, on the
data, how these relate to the training labels of rel-hm user-item-purchase:
  1. the cutoff dates of the pretraining pairs (user-pt-tve-1-hop/train) and of the
     recommendation training table, and whether they are the same set;
  2. per cutoff, the (customer, article) pairs bought in (t, t + 7 days], rebuilt from the
     transactions table, against the label pairs of the recommendation table (equal sets?);
  3. how many pretraining pairs have a non-empty window, how many of those are rows of the
     recommendation training table, and which share of its rows they cover;
  4. the 10% regime: the fine-tuning customers drawn exactly as helpers/rec_helper.subsample_users
     (fraction 0.1, seed 2026), and the share of non-empty pretraining windows whose customer is
     not among them.
Run inside the environment from the TVE root:  python /workspace/scripts/data/label_overlap.py
Writes /workspace/results/raw/label_overlap.csv (metric, value).
"""
import csv
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from relbench.base import Database

TASKS = "data/relbench/rel-hm/tasks"
DB_VIEW = "data/rel-hm/dbs/default_db"
OUT = "/workspace/results/raw/label_overlap.csv"
DELTA = pd.Timedelta(days=7)
FRACTION, SEED = 0.1, 2026          # as configs/rel-hm/ft-rec-128.yaml (rec.subsample_seed)


def pair_keys(customers: np.ndarray, articles: np.ndarray) -> np.ndarray:
    return customers.astype(np.int64) * 10_000_000 + articles.astype(np.int64)


def main():
    out = {}
    tr = Database.load(DB_VIEW).table_dict["transactions"].df[["customer_id", "article_id", "t_dat"]]
    tr = tr.sort_values("t_dat", kind="stable").reset_index(drop=True)
    dates = tr["t_dat"].to_numpy()
    n_articles_max = int(tr["article_id"].max())
    assert n_articles_max < 10_000_000

    rec = pd.read_parquet(os.path.join(TASKS, "user-item-purchase", "train.parquet"))
    rec["timestamp"] = pd.to_datetime(rec["timestamp"])
    pt = pq.read_table(os.path.join(TASKS, "user-pt-tve-1-hop", "train.parquet"),
                       columns=["customer_id", "timestamp"]).to_pandas()
    pt["timestamp"] = pd.to_datetime(pt["timestamp"])

    # 1. cutoffs
    rec_cut, pt_cut = np.sort(rec["timestamp"].unique()), np.sort(pt["timestamp"].unique())
    out["rec_train_rows"] = len(rec)
    out["rec_train_cutoffs"] = len(rec_cut)
    out["pt_train_pairs"] = len(pt)
    out["pt_train_cutoffs"] = len(pt_cut)
    out["cutoffs_identical"] = bool(len(rec_cut) == len(pt_cut) and (rec_cut == pt_cut).all())
    out["first_cutoff"] = str(pd.Timestamp(min(rec_cut.min(), pt_cut.min())).date())
    out["last_cutoff"] = str(pd.Timestamp(max(rec_cut.max(), pt_cut.max())).date())

    # 2.-3. per cutoff
    label_pairs = mismatched_pairs = rows_not_purchasing = purchasers_missing = 0
    pt_nonempty = pt_nonempty_in_rec = rec_rows_covered = 0
    nonempty_pairs = []
    for t in np.union1d(rec_cut, pt_cut):
        t = pd.Timestamp(t)
        lo = np.searchsorted(dates, np.datetime64(t), side="right")
        hi = np.searchsorted(dates, np.datetime64(t + DELTA), side="right")
        win = tr.iloc[lo:hi]
        wc, wa = win["customer_id"].to_numpy(), win["article_id"].to_numpy()
        buyers = np.unique(wc)

        r = rec[rec["timestamp"] == t]
        if len(r):
            ex = r[["customer_id", "article_id"]].explode("article_id")
            lab = np.unique(pair_keys(ex["customer_id"].to_numpy(), ex["article_id"].astype(np.int64).to_numpy()))
            label_pairs += len(lab)
            # window pairs of the customers that have a label row at t (missing rows counted below)
            m = np.isin(wc, r["customer_id"].to_numpy())
            true_pairs = np.unique(pair_keys(wc[m], wa[m]))
            mismatched_pairs += len(np.setxor1d(lab, true_pairs, assume_unique=True))
            rows_not_purchasing += int((~np.isin(r["customer_id"].to_numpy(), buyers)).sum())
            purchasers_missing += int((~np.isin(buyers, r["customer_id"].to_numpy())).sum())

        p = pt.loc[pt["timestamp"] == t, "customer_id"].to_numpy()
        ne = p[np.isin(p, buyers)]
        pt_nonempty += len(ne)
        if len(r):
            in_rec = np.isin(ne, r["customer_id"].to_numpy())
            pt_nonempty_in_rec += int(in_rec.sum())
            rec_rows_covered += len(np.unique(ne[in_rec]))
        nonempty_pairs.append(ne)
    out["rec_label_pairs"] = label_pairs
    out["rec_label_pairs_not_matching_window"] = mismatched_pairs
    out["rec_rows_customer_without_purchase_in_window"] = rows_not_purchasing
    out["purchasers_in_window_without_rec_row"] = purchasers_missing
    out["pt_pairs_nonempty_window"] = pt_nonempty
    out["share_pt_pairs_nonempty"] = round(pt_nonempty / len(pt), 4)
    out["pt_nonempty_pairs_that_are_rec_rows"] = pt_nonempty_in_rec
    out["share_pt_nonempty_that_are_rec_rows"] = round(pt_nonempty_in_rec / max(pt_nonempty, 1), 4)
    out["rec_rows_covered_by_pt_nonempty"] = rec_rows_covered
    out["share_rec_rows_covered_by_pt"] = round(rec_rows_covered / len(rec), 4)

    # 4. the 10% regime (same draw as helpers/rec_helper.subsample_users)
    users = np.sort(rec["customer_id"].unique())
    keep = np.random.default_rng(SEED).choice(users, size=int(round(FRACTION * len(users))), replace=False)
    ne_all = np.concatenate(nonempty_pairs)
    outside = ~np.isin(ne_all, keep)
    out["ft10_customers"] = len(keep)
    out["ft10_label_rows"] = int(rec["customer_id"].isin(keep).sum())
    out["pt_nonempty_pairs_outside_ft10_customers"] = int(outside.sum())
    out["share_pt_nonempty_outside_ft10_customers"] = round(float(outside.mean()), 4)
    out["ratio_pt_nonempty_outside_to_ft10_label_rows"] = round(int(outside.sum()) / out["ft10_label_rows"], 3)

    for k, v in out.items():
        print(f"{k}: {v}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(out.items())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

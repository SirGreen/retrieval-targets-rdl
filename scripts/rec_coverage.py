"""What do the recommendation lists look like? Best-seller reference and catalogue coverage.

1. Best sellers: every customer gets the same 12 articles, the most bought ones of the 7 days before
   the cutoff ("last_week") or of all time ("all_time"). Same labels and metrics as the models
   (RelBench's MAP@12 and Recall@12), so this is a floor for the two-tower rows of the paper.
2. The saved top-12 lists of every two-tower run (validation-selected learning rate): distinct
   articles recommended to the 67,144 test customers, how many of the 12 articles two customers
   have in common on average (over all pairs of customers; 12 = everybody gets the same list), and
   the share of the slots taken by the 100 best sellers of the week before the cutoff.

The saved lists are checked first: their per-customer AP must equal the saved per-customer AP that
the paper's numbers and bootstrap intervals come from.

Inside the environment, from the TVE root:  python /workspace/scripts/rec_coverage.py
Elsewhere: python scripts/rec_coverage.py --data <dir with db/ and tasks/ of relbench/rel-hm>
Writes results/tables/rec_popularity.csv and results/tables/rec_coverage.csv. CPU only, < 1 minute.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from basejepa.rec_metrics import per_user_ap  # noqa: E402

T = os.path.join(ROOT, "results", "tables")
K, N_ARTICLES = 12, 105_542          # results/raw/db_stats.csv
CUTOFFS = {"val": pd.Timestamp("2020-09-07"), "test": pd.Timestamp("2020-09-14")}


class Labels:
    """Next-week purchases of every customer, with vectorised AP@12 and Recall@12 (RelBench's definitions).

    main() checks the AP against basejepa.rec_metrics.per_user_ap and against the saved per-customer AP."""

    def __init__(self, true_items):
        self.true_items = true_items
        self.n = np.array([len(t) for t in true_items])
        owner = np.repeat(np.arange(len(true_items)), self.n)
        self.codes = np.sort(owner * N_ARTICLES + np.concatenate(true_items))

    def hits(self, pred):
        c = np.arange(len(pred))[:, None] * N_ARTICLES + np.asarray(pred).astype(np.int64)
        at = np.minimum(np.searchsorted(self.codes, c), len(self.codes) - 1)
        return self.codes[at] == c

    def ap(self, pred):
        h = self.hits(pred)
        return (h * h.cumsum(1) / np.arange(1, K + 1)).sum(1) / np.minimum(self.n, K)

    def recall(self, pred):
        return self.hits(pred).sum(1) / self.n


def shared_by_two(pred) -> float:
    """Mean number of common articles in the lists of two different customers, over all pairs.

    An article in the lists of c customers is common to c(c-1)/2 pairs, so no pair is enumerated."""
    c = np.bincount(np.asarray(pred).ravel(), minlength=N_ARTICLES).astype(np.float64)
    n = len(pred)
    return float((c * (c - 1)).sum() / (n * (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/relbench/rel-hm")
    args = ap.parse_args()

    tr = pd.read_parquet(os.path.join(args.data, "db", "transactions.parquet"), columns=["t_dat", "article_id"])
    tr["t_dat"] = pd.to_datetime(tr["t_dat"])
    labels = {}
    for split in CUTOFFS:
        df = pd.read_parquet(os.path.join(args.data, "tasks", "user-item-purchase", f"{split}.parquet"))
        assert (pd.to_datetime(df["timestamp"]) == CUTOFFS[split]).all()
        labels[split] = Labels([np.asarray(a) for a in df["article_id"]])

    # ---- 1. the same best sellers for everyone ----
    rows, last_week = [], {}
    for split, cutoff in CUTOFFS.items():
        past = tr[tr["t_dat"] <= cutoff]
        week = past[past["t_dat"] > cutoff - pd.Timedelta(days=7)]
        for name, part in (("last_week", week), ("all_time", past)):
            order = np.argsort(-np.bincount(part["article_id"].to_numpy(), minlength=N_ARTICLES), kind="stable")
            if name == "last_week":
                last_week[split] = order
            pred = np.tile(order[:K], (len(labels[split].n), 1))
            ap_ = labels[split].ap(pred)
            assert np.allclose(ap_, per_user_ap(labels[split].true_items, pred))
            rows.append({"split": split, "reference": f"best_sellers_{name}", "map": 100 * ap_.mean(),
                         "recall": 100 * labels[split].recall(pred).mean(), "customers": len(pred)})
    pop = pd.DataFrame(rows)
    pop.to_csv(os.path.join(T, "rec_popularity.csv"), index=False)
    print(pop.round(3).to_string(index=False))

    # ---- 2. coverage of the saved lists ----
    rank = np.empty(N_ARTICLES, dtype=np.int64)
    rank[last_week["test"]] = np.arange(N_ARTICLES)
    rows = []
    for regime, suffix in (("all", ""), ("10%", "-f10")):
        s = pd.read_csv(os.path.join(T, f"rec_summary{suffix}.csv"))
        for _, r in s[s["head"] == "twotower"].iterrows():
            run_dir = os.path.join(ROOT, r["log_dir"])
            preds = [np.load(os.path.join(run_dir, f"run{i}-best-test-pred.npy")) for i in range(1, int(r["test_n"]) + 1)]
            for i, p in enumerate(preds, 1):
                saved = np.load(os.path.join(run_dir, f"run{i}-best-test-ap.npy"))
                assert np.allclose(labels["test"].ap(p), saved), (regime, r["method"], i)
            cov = np.array([len(np.unique(p)) for p in preds])
            assert all((np.diff(np.sort(p, axis=1), axis=1) > 0).all() for p in preds)  # no repeats in a list
            both = np.array([shared_by_two(p) for p in preds])
            head = np.array([(rank[p] < 100).mean() for p in preds])
            rows.append({"regime": regime, "method": r["method"], "seeds": len(preds),
                         "distinct_articles_mean": cov.mean(), "distinct_articles_std": cov.std(ddof=1),
                         "distinct_articles_min": cov.min(), "distinct_articles_max": cov.max(),
                         "shared_by_two_customers_mean": both.mean(), "shared_by_two_customers_std": both.std(ddof=1),
                         "share_slots_top100_mean": head.mean(), "share_slots_top100_std": head.std(ddof=1)})
    cov = pd.DataFrame(rows)
    cov["articles_bought_in_test_week"] = len(np.unique(np.concatenate(labels["test"].true_items)))
    cov.to_csv(os.path.join(T, "rec_coverage.csv"), index=False)
    print(cov.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

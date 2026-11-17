"""Cold-start articles of the recommendation task.

Counts, for the validation and the test window of rel-hm user-item-purchase, how many of the
purchased articles (and of the (customer, article) label pairs) have no transaction in the
pretraining period, i.e. at or before the validation cutoff 2020-09-07, the end of the last
pretraining window. Their ID embeddings are never trained by pretraining.
Also reports the share of label pairs whose article the customer bought before the cutoff
(repeat purchases; the only pairs the ID-GNN head can rank).

Run inside the environment from the TVE root:  python /workspace/scripts/data/cold_start.py
Writes /workspace/results/raw/cold_start.csv.
"""
import csv
import os

import numpy as np
import pandas as pd
from relbench.base import Database

VAL_TS = pd.Timestamp("2020-09-07")
TASK = "data/relbench/rel-hm/tasks/user-item-purchase"
OUT = "/workspace/results/raw/cold_start.csv"

db = Database.load("data/rel-hm/dbs/default_db")
tr = db.table_dict["transactions"].df[["customer_id", "article_id", "t_dat"]]
n_articles = len(db.table_dict["article"].df)
seen_pretrain = np.zeros(n_articles, dtype=bool)
seen_pretrain[tr.loc[tr["t_dat"] <= VAL_TS, "article_id"].unique()] = True

rows = []
for split in ["val", "test"]:
    df = pd.read_parquet(os.path.join(TASK, f"{split}.parquet"))
    cutoff = pd.to_datetime(df["timestamp"]).iloc[0]
    pairs = df[["customer_id", "article_id"]].explode("article_id").astype({"article_id": "int64"})
    articles = pairs["article_id"].unique()
    cold_articles = (~seen_pretrain[articles]).sum()
    cold_pairs = (~seen_pretrain[pairs["article_id"].to_numpy()]).sum()
    # repeat purchases: the customer bought the article at or before the split's cutoff
    hist = tr[tr["t_dat"] <= cutoff][["customer_id", "article_id"]].drop_duplicates()
    repeat = pairs.merge(hist, on=["customer_id", "article_id"], how="inner")
    rows.append({
        "split": split, "cutoff": str(cutoff.date()), "customers": len(df), "label_pairs": len(pairs),
        "distinct_articles": len(articles),
        "articles_without_pretraining_purchase": int(cold_articles),
        "share_articles_cold": round(float(cold_articles / len(articles)), 4),
        "label_pairs_with_cold_article": int(cold_pairs),
        "share_pairs_cold": round(float(cold_pairs / len(pairs)), 4),
        "repeat_purchase_pairs": len(repeat),
        "share_pairs_repeat": round(float(len(repeat) / len(pairs)), 4),
    })
    print(rows[-1])
rows.append({"split": "all", "cutoff": str(VAL_TS.date()), "customers": "", "label_pairs": "",
             "distinct_articles": n_articles,
             "articles_without_pretraining_purchase": int((~seen_pretrain).sum()),
             "share_articles_cold": round(float((~seen_pretrain).mean()), 4)})
print(rows[-1])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {OUT}")

"""End-of-pretraining diagnostics of the JEPA runs.

Every JEPA pretraining run logs collapse and retrieval diagnostics to run1-diagnostics.csv (one row
per 100 steps; src/basejepa/diagnostics.py). This script averages the rows after step 70,000, the
last eighth of the 81,000 steps:
    z_rankme     effective rank (RankMe) of the customer embeddings of a batch, at most 128
    item_cands   articles in the retrieval pool of a batch
    item_acc     share of the positives that rank first in that pool (chance: 1 / item_cands)
    item_seeds   customers of the batch with a non-empty window
Mind the settings when comparing: the two-layer runs use batches of 512 pairs with mixed cutoffs, the
three-layer runs batches of 1,024 pairs with one cutoff, and both the rank and the pool depend on that.

Run folders are read from logs/main/logdir_pt-user-*.txt (written by scripts/runs/pretrain_queue.sh).
Usage: python scripts/pretrain_diagnostics.py      Writes results/tables/pretrain_diagnostics.csv
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TVE = os.path.join(ROOT, "third_party", "task-vector-estimation")
# method name of the analysis scripts -> (name of the pretraining run, batches)
RUNS = {"basejepa": ("basejepa", "512, mixed cutoffs"), "item-ref": ("forest-item-ref", "512, mixed cutoffs"),
        "control": ("forest-control", "1024, same cutoff"), "link": ("forest-link", "1024, same cutoff"),
        "item": ("forest-item", "1024, same cutoff"), "item-noid": ("forest-item-noid", "1024, same cutoff"),
        "full": ("forest-full", "1024, same cutoff")}
COLS = ["z_std", "z_rankme", "item_loss", "item_acc", "item_cands", "item_seeds", "item_pos"]
AFTER = 70_000


def main():
    rows = []
    for method, (run, batches) in RUNS.items():
        pointer = os.path.join(ROOT, "logs", "main", f"logdir_pt-user-{run}.txt")
        if not os.path.exists(pointer):
            print(f"skip {method}: no pretraining run")
            continue
        with open(pointer, encoding="utf-8") as f:
            folder = f.read().strip().replace("\\", "/").split("/logs/")[1]
        d = pd.read_csv(os.path.join(TVE, "logs", folder, "run1-diagnostics.csv"), on_bad_lines="skip")
        end = d[d["step"] > AFTER]
        assert end["step"].max() >= 80_000, (method, end["step"].max())
        rows.append({"method": method, "batches": batches, "rows": len(end),
                     **{c: end[c].mean() for c in COLS if c in end}, "log_dir": "logs/" + folder})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "tables", "pretrain_diagnostics.csv"), index=False)
    print(out.drop(columns="log_dir").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

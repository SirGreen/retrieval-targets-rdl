"""Validation-only summary of pilot runs (hyperparameters are chosen on validation data only).

Reads every per_seed_results.json under the given log directory files and prints, per run, the
validation metrics, the best epoch and the validation curve. Test metrics are deliberately not read.

Usage: python scripts/pilot_summary.py [/workspace/logs/pilot_ft] [--csv results/raw/pilot_val.csv]
"""
import argparse
import csv
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="/workspace/logs/pilot_ft")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(args.out_dir, "logdir_*.txt"))):
        run_dir = open(path).read().strip()
        rec_path = os.path.join(run_dir, "per_seed_results.json")
        if not os.path.exists(rec_path):
            continue
        rec = json.load(open(rec_path))
        curves = json.load(open(os.path.join(run_dir, "curves.json")))
        val = rec["per_seed"]["val"]
        for i, seed in enumerate(rec["seeds"]):
            curve = [round(100 * e["val_link_prediction_map"], 3) for e in curves[i]["curve"]]
            rows.append({
                "name": rec["name"], "head": rec.get("head"), "lr": rec["lr"], "seed": seed,
                "val_map_x100": round(100 * val["link_prediction_map"][i], 4),
                "val_recall_x100": round(100 * val["link_prediction_recall"][i], 4),
                "best_epoch": curves[i]["best_epoch"], "val_map_curve_x100": " ".join(map(str, curve)),
                "git_commit": rec.get("git_commit"), "wandb_run_id": rec.get("wandb_run_id"),
                "log_dir": run_dir,
            })
    for r in rows:
        print(f"{r['name']:<58} seed {r['seed']} lr {r['lr']}: val MAP {r['val_map_x100']:.3f}  "
              f"recall {r['val_recall_x100']:.3f}  best epoch {r['best_epoch']}  curve [{r['val_map_curve_x100']}]")
    if args.csv and rows:
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()

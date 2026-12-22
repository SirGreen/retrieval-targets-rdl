"""Recommendation results: learning-rate selection, summary and contrasts.

Reads results/raw/finetune.csv (scripts/collect_results.py). Main runs are named
    ft-rec-<head>-<method>-lr<lr>            head in {twotower, idgnn}
(names with a further suffix, e.g. "-pilot", are ignored). For every (head, method):
  * the learning rate with the best MEAN VALIDATION MAP over seeds is selected;
  * validation and test MAP@12 / Recall@12 are reported as mean +- std over seeds (x100).
Contrasts fixed in advance, per head, as differences of the seed-mean test MAP
with paired bootstrap 95% intervals over test customers (per-user AP saved by the training scripts):
    +Item - Control, +Link - Control, +Item+Link - max(+Item, +Link), +Item+Link - TVE-1,
    Control - pooled-target JEPA.
"max(+Item, +Link)" is the cell with the higher mean VALIDATION MAP.
For linked cells of the two-tower head the test metric of the second, permuted batch order
("test_permuted") is reported next to the regular one.

Post hoc contrasts (article IDs, reference settings, depth and batching) are computed
the same way for every pair whose two runs are present, and written to a separate file.

Matched contrasts (the paper's Fig. 2): both sides of every pair use the SAME
fine-tuning setting (depth and batching), so every pretraining objective is compared with "no
pretraining" under its own setting, and item-level targets with pooled targets in every setting.
"seeds_separated" is true if all fine-tuning seeds of one side lie above all seeds of the other; the
bootstrap intervals alone cover the test customers, not the seeds.

Outputs: results/tables/rec_summary<suffix>.csv, rec_contrasts<suffix>.csv, rec_posthoc<suffix>.csv,
rec_matched<suffix>.csv (LaTeX table and figure: scripts/make_paper_tables.py, make_paper_figures.py).
Usage: python scripts/analyze_rec.py [--boot 2000] [--suffix ""] [--methods ...]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Fine-tuning settings: every method belongs to exactly one, whose first entry is "no pretraining".
SETTINGS = {"2 layers, mixed cutoffs": ["scratch", "tve1", "basejepa", "item-ref"],
            "3 layers, same cutoff": ["scratch3", "control", "link", "item", "full", "item-noid"],
            "3 layers, mixed cutoffs": ["scratch3m", "control-m", "item-m"]}
SETTING_OF = {m: name for name, ms in SETTINGS.items() for m in ms}
METHODS = list(SETTING_OF)
HEADS = ["twotower", "idgnn"]
MAP, RECALL = "link_prediction_map", "link_prediction_recall"
CONTRASTS = [("item", "control", "+Item $-$ Control"), ("link", "control", "+Link $-$ Control"),
             ("full", "BEST", "+Item+Link $-$ max(+Item, +Link)"), ("full", "tve1", "+Item+Link $-$ TVE-1"),
             ("control", "basejepa", "Control $-$ pooled-target JEPA")]
POSTHOC = [("item-noid", "control", "no-ids"), ("item", "item-noid", "no-ids"),
           ("item-ref", "basejepa", "reference-settings"), ("item-ref", "scratch", "reference-settings"),
           ("item-ref", "tve1", "reference-settings"),
           ("scratch3m", "scratch", "depth-batching"), ("scratch3", "scratch3m", "depth-batching"),
           ("item-m", "control-m", "mixed-cutoff"), ("control-m", "scratch3m", "mixed-cutoff"),
           ("item-m", "scratch3m", "mixed-cutoff"), ("item-m", "scratch", "mixed-cutoff")]
# (a, b, research question of the paper): matched pairs. RQ1 item-level vs pooled
# targets, RQ2 linking, RQ3 pretraining vs none, "setting": no pretraining on both sides.
MATCHED = ([("item-ref", "basejepa", "RQ1"), ("item", "control", "RQ1"), ("item-noid", "control", "RQ1"),
            ("item-m", "control-m", "RQ1"),
            ("link", "control", "RQ2"), ("full", "item", "RQ2")]
           + [(m, ms[0], "RQ3") for ms in SETTINGS.values() for m in ms[1:]]
           + [("scratch3m", "scratch", "setting"), ("scratch3", "scratch3m", "setting")])


def load_ap(log_dir, tag="best-test-ap"):
    run_dir = os.path.join(ROOT, log_dir)
    files = sorted(f for f in os.listdir(run_dir) if re.fullmatch(rf"run\d+-{tag}\.npy", f)) if os.path.isdir(run_dir) else []
    return np.stack([np.load(os.path.join(run_dir, f)) for f in files]).mean(0) if files else None


def bootstrap_means(aps, boot, seed=0, chunk=50):
    """MAP (x100) of every method on ``boot`` resamples of the test customers -> {method: (boot,)}.

    All methods see the same resamples, so differences of these means are paired bootstrap
    differences. A resample is held as its customer counts, which makes one pass serve all methods."""
    methods, rng = list(aps), np.random.default_rng(seed)
    values = 100 * np.stack([aps[m] for m in methods], axis=1).astype(np.float64)      # customers x methods
    n, out = len(values), []
    for start in range(0, boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, boot - start), n))
        counts = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)
        out.append(counts @ values / n)
    return dict(zip(methods, np.concatenate(out).T)) if out else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "results", "raw", "finetune.csv"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--suffix", default="", help="run-name suffix of the runs to analyse (default: main runs)")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    pat = re.compile(rf"^ft-rec-(twotower|idgnn)-(.+)-lr([0-9.e-]+){re.escape(args.suffix)}$")
    parsed = df["name"].map(lambda n: pat.match(str(n)))
    df = df[parsed.notna()].copy()
    df["head"] = [m.group(1) for m in parsed[parsed.notna()]]
    df["method"] = [m.group(2) for m in parsed[parsed.notna()]]
    df = df[df["method"].isin(args.methods)]

    rows = []
    for (head, method), g in df.groupby(["head", "method"]):
        val_map = g[(g["split"] == "val") & (g["metric"] == MAP)].groupby("log_dir")["value"].mean()
        best = val_map.idxmax()
        sel = g[g["log_dir"] == best]

        def stat(split, metric):
            v = 100 * sel[(sel["split"] == split) & (sel["metric"] == metric)]["value"]
            return (v.mean(), v.std(ddof=1) if len(v) > 1 else float("nan"), len(v))

        row = {"head": head, "method": method, "selected_lr": sel["lr"].iloc[0],
               "lrs_tried": " ".join(str(x) for x in sorted(g["lr"].unique())), "log_dir": best}
        for split in ("val", "test", "test_permuted"):
            for metric, short in ((MAP, "map"), (RECALL, "recall")):
                m, s, n = stat(split, metric)
                row[f"{split}_{short}_mean"], row[f"{split}_{short}_std"] = m, s
            row[f"{split}_n"] = n
        rows.append(row)
    summary = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    summary.to_csv(os.path.join(ROOT, "results", "tables", f"rec_summary{args.suffix}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = ["head", "method", "selected_lr", "val_n", "val_map_mean", "val_map_std", "test_map_mean", "test_map_std",
                "test_recall_mean", "test_recall_std", "test_permuted_map_mean"]
        print(summary[cols].round(3).to_string(index=False))

    def seeds(log_dir):
        """Test MAP (x100) of every fine-tuning seed, in seed order."""
        g = df[(df["log_dir"] == log_dir) & (df["split"] == "test") & (df["metric"] == MAP)]
        return 100 * g.sort_values("seed")["value"].to_numpy()

    # ---- contrasts (paired bootstrap over test customers) ----
    crow, prow, mrow = [], [], []
    for head in HEADS:
        s = summary[summary["head"] == head].set_index("method")
        aps = {m: load_ap(s.loc[m, "log_dir"]) for m in s.index}
        aps = {m: a for m, a in aps.items() if a is not None}
        if not aps:
            continue
        n = len(next(iter(aps.values())))
        assert all(len(a) == n for a in aps.values()), f"{head}: different test customers"
        boot = bootstrap_means(aps, args.boot)

        def contrast(a, b):
            d = 100 * (aps[a] - aps[b])
            boots = boot[a] - boot[b] if args.boot else np.array([np.nan])   # same customers on both sides
            return {"diff_test_map": d.mean(), "ci_low": np.percentile(boots, 2.5),
                    "ci_high": np.percentile(boots, 97.5), "n_test_customers": n, "status": "ok"}

        for a, b, label in CONTRASTS:
            if b == "BEST":
                cands = [m for m in ("item", "link") if m in s.index]
                if not cands:
                    continue
                b = max(cands, key=lambda m: s.loc[m, "val_map_mean"])
            if a not in aps or b not in aps:
                crow.append({"head": head, "contrast": label, "a": a, "b": b, "status": "missing run: comparison not available"})
                continue
            crow.append({"head": head, "contrast": label, "a": a, "b": b, **contrast(a, b)})
        for a, b, group in POSTHOC:
            if a in aps and b in aps:
                prow.append({"head": head, "contrast": f"{a} - {b}", "a": a, "b": b, "group": group,
                             "a_val_map": s.loc[a, "val_map_mean"], "b_val_map": s.loc[b, "val_map_mean"],
                             **contrast(a, b)})
        for a, b, rq in MATCHED:
            if a in aps and b in aps:
                sa, sb = seeds(s.loc[a, "log_dir"]), seeds(s.loc[b, "log_dir"])
                assert rq == "setting" or SETTING_OF[a] == SETTING_OF[b], (a, b)
                mrow.append({"head": head, "rq": rq, "setting": SETTING_OF[a], "a": a, "b": b, **contrast(a, b),
                             "diff_test_recall": s.loc[a, "test_recall_mean"] - s.loc[b, "test_recall_mean"],
                             "seeds_separated": bool(sa.min() > sb.max() or sa.max() < sb.min()),
                             "a_seeds": " ".join(f"{x:.3f}" for x in sa), "b_seeds": " ".join(f"{x:.3f}" for x in sb)})
    for rows_, name in ((crow, "rec_contrasts"), (prow, "rec_posthoc"), (mrow, "rec_matched")):
        table = pd.DataFrame(rows_)
        table.to_csv(os.path.join(ROOT, "results", "tables", f"{name}{args.suffix}.csv"), index=False)
        if len(table):
            with pd.option_context("display.width", 250, "display.max_columns", 40):
                print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

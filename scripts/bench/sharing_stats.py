"""How much would a same-cutoff batch be linked?

For each batch size, draw same-cutoff batches of the shared pretraining subsample and report, for the
context view and for the target view, the share of article nodes that occur in at least two trees
and the share of seeds linked to at least one other seed. CPU only.

Run inside the environment from the TVE root:
  python /workspace/scripts/bench/sharing_stats.py --batch_sizes 256 512 1024 2048 --n_batches 40 \
      [--locality none last_article last_product_type] [--workers 8]
Writes /workspace/results/raw/sharing_stats.csv (one row per batch size, view and batching).
"""
import argparse
import copy
import os
import sys
import time

sys.path.insert(0, "/workspace/tests")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from conftest import load_cfg  # noqa: E402
from src.helpers.basejepa_train_helper import get_paired_loaders  # noqa: E402
from src.helpers.dataset_helper import get_data  # noqa: E402
from basejepa.forest import sharing_stats  # noqa: E402
from basejepa.locality import locality_keys  # noqa: E402
from basejepa.target_view import make_target_view  # noqa: E402

ROOT = "customer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--n_batches", type=int, default=40)
    ap.add_argument("--locality", nargs="+", default=["none"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="/workspace/results/raw/sharing_stats.csv")
    args = ap.parse_args()

    cfg = load_cfg(batch_size=512)
    cfg.jepa.same_cutoff = True
    data_dict = get_data(cfg, torch.device("cpu"))
    rows = []
    for locality in args.locality:
        for bs in args.batch_sizes:
            c = copy.deepcopy(cfg)
            c.train.batch_size = bs
            c.train.num_workers = args.workers
            c.jepa.target_num_workers = args.workers
            c.jepa.locality = locality
            t0 = time.time()
            loaders, delta = get_paired_loaders(c, data_dict, splits=("train",))
            acc = {"context": [], "target": []}
            sizes = []
            for i, (ctx, tgt) in enumerate(zip(*loaders["train"])):
                assert ctx[ROOT].seed_time.unique().numel() == 1
                acc["context"].append(sharing_stats(ctx, ROOT))
                view, _ = make_target_view(tgt, ROOT, delta)
                acc["target"].append(sharing_stats(view, ROOT))
                sizes.append({"ctx_transactions": ctx["transactions"].num_nodes,
                              "ctx_articles": ctx["article"].num_nodes})
                if i + 1 == args.n_batches:
                    break
            del loaders
            for view_name, stats in acc.items():
                df = pd.DataFrame(stats)
                row = {"batching": locality, "batch_size": bs, "view": view_name, "n_batches": len(df)}
                row.update({k: float(df[k].mean()) for k in df.columns})
                row.update({f"{k}_std": float(df[k].std()) for k in ("shared_node_rate", "linked_seed_rate")})
                if view_name == "context":
                    row["transactions_per_batch"] = float(np.mean([s["ctx_transactions"] for s in sizes]))
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            print(f"  ({locality}, B={bs}: {time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

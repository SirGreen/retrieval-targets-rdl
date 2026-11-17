"""Step time and peak GPU memory of the 2x2 design cells.

For each (batch size, depth, linking, item-level targets) setting: paired-loader throughput with the
given number of sampler workers, model step time on cached GPU batches, and peak GPU memory of a
training step including the diagnostics pass.

Run inside the environment from the TVE root:
  python /workspace/scripts/bench/profile_forest.py --batch_sizes 512 1024 2048 --layers 3 \
      --cells control link item full [--ctx_workers 6 --tgt_workers 4] [--steps 30]
Writes /workspace/results/raw/profile_forest.csv.
"""
import argparse
import copy
import os
import sys
import time

sys.path.insert(0, "/workspace/tests")
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from conftest import load_cfg  # noqa: E402
from src.helpers.basejepa_train_helper import build_model, compute_losses, get_paired_loaders  # noqa: E402
from src.helpers.dataset_helper import get_data  # noqa: E402
from basejepa.ema import ema_update  # noqa: E402

CELLS = {"control": (False, False), "link": (True, False), "item": (False, True), "full": (True, True)}
ROOT = "customer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--layers", type=int, nargs="+", default=[3])
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--ctx_workers", type=int, default=6)
    ap.add_argument("--tgt_workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--loader_batches", type=int, default=60)
    ap.add_argument("--same_cutoff", type=int, default=1)
    ap.add_argument("--out", default="/workspace/results/raw/profile_forest.csv")
    args = ap.parse_args()

    device = torch.device("cuda")
    base = load_cfg("/workspace/configs/rel-hm/user-basejepa-ema-cosine.yaml", batch_size=512)
    data_dict = get_data(base, device)
    p_empty = {k: 0.89 for k in base.jepa.target_types}
    rows = []
    for bs in args.batch_sizes:
        cfg = copy.deepcopy(base)
        cfg.train.batch_size = bs
        cfg.train.num_workers, cfg.jepa.target_num_workers = args.ctx_workers, args.tgt_workers
        cfg.jepa.same_cutoff = bool(args.same_cutoff)
        loaders, delta = get_paired_loaders(cfg, data_dict, splits=("train",))
        cached, t0 = [], None
        for i, (ctx, tgt) in enumerate(zip(*loaders["train"])):
            if i == 10:
                t0 = time.time()
            if len(cached) < 8:
                cached.append((ctx, tgt))
            if i == 10 + args.loader_batches:
                break
        loader_rate = args.loader_batches / (time.time() - t0)
        del loaders
        for layers in args.layers:
            for cell in args.cells:
                link, item = CELLS[cell]
                c = copy.deepcopy(cfg)
                c.model.gnn_layers = layers
                c.jepa.link_types = ["article"] if link else []
                c.jepa.item_type = "article" if item else None
                c.jepa.item_tau, c.jepa.item_gamma = 0.1, 1.0
                c.model.shallow_list = ["article"] if item else []
                row = {"batch_size": bs, "layers": layers, "cell": cell, "same_cutoff": bool(args.same_cutoff),
                       "ctx_workers": args.ctx_workers, "tgt_workers": args.tgt_workers,
                       "loader_it_per_s": loader_rate}
                try:
                    torch.manual_seed(0)
                    model = build_model(c, data_dict).to(device)
                    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t_model = 0.0
                    for i in range(args.steps):
                        ctx, tgt = cached[i % len(cached)]
                        ctx, tgt = ctx.clone().to(device), tgt.clone().to(device)
                        torch.cuda.synchronize(); t1 = time.time()
                        out = model(ctx, tgt, ROOT, delta)
                        loss, _ = compute_losses(c, out, ctx, ROOT, None, p_empty)
                        opt.zero_grad(); loss.backward(); opt.step()
                        ema_update(model.target, torch.nn.ModuleDict(model.context_modules()), 0.996)
                        torch.cuda.synchronize()
                        if i >= 5:
                            t_model += time.time() - t1
                    row.update({"model_it_per_s": (args.steps - 5) / t_model,
                                "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20, "status": "ok"})
                    del model, opt, out, loss
                except torch.cuda.OutOfMemoryError:
                    row.update({"model_it_per_s": float("nan"), "peak_gpu_mib": float("nan"), "status": "oom"})
                torch.cuda.empty_cache()
                rows.append(row)
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

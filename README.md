# retrieval-targets-rdl

Code to reproduce the experiments on item-level retrieval targets for next-window pretraining on
relational databases: RelBench `rel-hm` (H&M), task `user-item-purchase`.

| Path | Content |
|---|---|
| `src/basejepa/` | Target view, pooled objective, item-level retrieval loss (`item_targets.py`), same-cutoff batches (`batching.py`), linked forest (`forest.py`), EMA, recommendation losses and metrics |
| `third_party/task-vector-estimation/` | Subset of the TVE code (MIT) with the JEPA pretraining script and the two-tower and ID-GNN recommendation heads; see `third_party/UPSTREAM.md` |
| `configs/rel-hm/` | Pretraining configs (TVE-1, pooled-target JEPA, the 2x2 design, the post hoc variants, the pilots) and the fine-tuning config |
| `scripts/` | Data preparation, job queues, probes, statistics, result collection and analysis |
| `tests/` | Leakage, target-view, linked-forest, item-loss and metric tests |
| `results/` | All results of the paper: raw run metrics, analysis tables, Table 1 and Fig. 2 as LaTeX, and `SUPPLEMENT.md` |
| `docker/` | Pinned environment |

## Environment

Python 3.10.14, PyTorch 2.1.2 (CUDA 12.1), PyG 2.4.0, pyg_lib 0.3.1, PyTorch Frame 0.2.3,
RelBench 1.1.0 (full freeze in `docker/pip-freeze.txt`). x86_64 Linux, one NVIDIA GPU.

```bash
docker build -t basejepa-env:1 docker/
```

`scripts/dk.sh <command>` runs a command in the container (repository at `/workspace`, working
directory `third_party/task-vector-estimation`, data and weights in the Docker volumes
`basejepa-data` and `basejepa-weights`, W&B offline). Without Docker, link the repository to
`/workspace`, build a Python environment from `docker/pip-freeze.txt` and use
`ENV_PREFIX=<env> scripts/local_env.sh <command>`. Run the commands below from the repository root;
the folder must be a git repository with at least one commit (every run records its commit).

## Data

1. TVE's released pretraining tables: download `data.zip` from the Google Drive folder linked in the
   [TVE repository](https://github.com/quang-truong/task-vector-estimation), then
   ```bash
   scripts/dk.sh python /workspace/scripts/setup/extract_tve_data.py /workspace/downloads/data.zip data --datasets rel-hm
   scripts/dk.sh python /workspace/scripts/setup/register_tasks.py
   ```
2. RelBench database, text encoder and feature cache (needs network access once):
   ```bash
   HF_HUB_OFFLINE=0 scripts/dk.sh python /workspace/scripts/data/task_stats.py
   ```
3. Shared pretraining subsample (6M customer-cutoff pairs, seed 2026, all windows end on or before
   the validation cutoff):
   ```bash
   scripts/dk.sh python /workspace/scripts/data/make_pretrain_subsample.py --root user --n_train 6000000
   ```

## Tests

```bash
scripts/dk.sh python -m pytest -q -p no:cacheprovider /workspace/tests
```

## Experiments

1. **Pretraining** (81 x 1000 steps, final checkpoints; progress in `logs/main/summary.log`):
   ```bash
   scripts/dk.sh env METHODS="tve1 basejepa forest-control forest-link forest-item forest-full forest-item-noid forest-item-ref" \
     bash /workspace/scripts/runs/pretrain_queue.sh
   ```
   `basejepa` is the pooled-target JEPA with the reference settings; `forest-*` are the cells of the
   2x2 design (Control, +Link, +Item, +Item+Link) and the post hoc variants (+Item without article
   IDs; +Item with the reference settings).
2. **Pilots of the item-level loss** (validation data only):
   ```bash
   scripts/dk.sh bash /workspace/scripts/runs/pilot_item.sh
   scripts/dk.sh python /workspace/scripts/pilot_summary.py /workspace/logs/pilot_ft
   ```
3. **Recommendation fine-tuning** (learning rates 1e-3 and 3e-4, 3 seeds; two-tower 20 epochs,
   ID-GNN 5 epochs; several workers can run in parallel on one job list):
   ```bash
   # all training customers, both heads
   scripts/dk.sh bash /workspace/scripts/runs/rec_worker.sh
   # 10% of the training customers, two-tower
   scripts/dk.sh env HEADS=twotower FRACTION=0.1 EPOCHS_TWOTOWER=10 TAG=-f10 bash /workspace/scripts/runs/rec_worker.sh
   # post hoc runs (repeat with the 10% settings above), and ID-GNN for item-ref
   scripts/dk.sh env HEADS=twotower METHODS="item-noid item-ref scratch3m control-m item-m" bash /workspace/scripts/runs/rec_worker.sh
   scripts/dk.sh env HEADS=idgnn METHODS=item-ref bash /workspace/scripts/runs/rec_worker.sh
   ```
4. **Probes on frozen customer embeddings**:
   ```bash
   scripts/dk.sh python /workspace/scripts/probes/make_probe_set.py --n_train_subsample 6000000
   scripts/dk.sh bash /workspace/scripts/runs/probes_forest.sh
   ```
5. **Statistics**: linking statistics (`scripts/bench/sharing_stats.py`), step time and memory
   (`scripts/bench/profile_forest.py`), cold-start articles (`scripts/data/cold_start.py`), overlap
   of item-level targets with the recommendation labels (`scripts/data/label_overlap.py`), distinct
   articles per pretraining window (`scripts/data/window_sizes.py`); each writes a CSV to
   `results/raw/`.
6. **Analysis**:
   ```bash
   python scripts/collect_results.py                    # run directories -> results/raw/finetune.csv
   python scripts/analyze_rec.py                        # all training customers
   python scripts/analyze_rec.py --suffix=-f10          # limited fine-tuning setting (10%)
   python scripts/rec_coverage.py --data <relbench rel-hm folder with db/ and tasks/>
   python scripts/pretrain_diagnostics.py
   python scripts/probes/bootstrap_probes.py
   python scripts/make_paper_tables.py                  # Table 1
   python scripts/make_paper_figures.py                 # Fig. 2
   python scripts/make_supplement.py                    # results/SUPPLEMENT.md
   ```
   Learning rates are selected on mean validation MAP; contrasts use paired bootstrap intervals over
   test customers. Outputs: `results/tables/` (CSV), `results/tables/latex/`, `results/figures/latex/`
   and `results/SUPPLEMENT.md`.

## Results

`results/` holds the outputs of every run reported in the paper, so the tables can be checked
without training anything:

- `results/raw/`: metrics of every fine-tuning run (`finetune.csv`: method, setting, learning rate,
  seed, split, MAP@12 and Recall@12), the pilots, the probes and the data statistics.
  Run directories in it are relative to the repository root.
- `results/tables/`: learning-rate selection, all contrasts with bootstrap intervals, coverage of the
  recommendation lists, pretraining diagnostics and probe intervals (CSV).
- `results/tables/latex/rec_table.tex` and `results/figures/latex/contrasts.tex`: Table 1 and
  Fig. 2 of the paper.
- `results/SUPPLEMENT.md`: every table that the paper only summarizes (Recall, ID-GNN, all
  contrasts, list coverage and overlap, best-seller reference, diagnostics, window sizes, probes).

`make_paper_tables.py`, `make_paper_figures.py` and `make_supplement.py` rebuild their outputs from
these files alone. `analyze_rec.py` (bootstrap intervals) and `rec_coverage.py` (list coverage)
also need the per-customer AP and top-12 lists that the training scripts save in each run directory
(about 1.5 GB in total; not included). Run them only with those run directories in place: without
them `analyze_rec.py` overwrites the contrast tables with empty files.

## License

`third_party/task-vector-estimation/` is MIT-licensed (`third_party/task-vector-estimation/LICENSE`);
the ID-GNN head is adapted from RelBench (MIT, `third_party/LICENSE.relbench`).

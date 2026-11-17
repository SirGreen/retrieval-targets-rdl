# Third-party code

## task-vector-estimation (TVE)

- Upstream: https://github.com/quang-truong/task-vector-estimation
- Base commit: `48445da63c0f952581e2d165038bf670a26f4731` (2026-02-22). The upstream `LICENSE` was
  added later in commit `ad435252f9d4e500043fc35121e736a68acd49d1` and is included unchanged.
- License: MIT, Copyright (c) 2025 Quang Truong (`task-vector-estimation/LICENSE`).
- Paper: Truong et al., "A Pre-training Framework for Relational Data with Information-theoretic
  Principles", NeurIPS 2025, doi:10.52202/085713-0277.
- Only the parts of `src/` used here are included (backbone, data and task helpers, TVE-1
  pretraining). The MAE, contrastive and supervised-baseline trainers, the upstream configs and the
  notebooks are omitted.

Files added in this copy:
- `src/models/basejepa.py`, `src/helpers/basejepa_train_helper.py`, `src/train_basejepa.py`:
  next-window JEPA pretraining with pooled and item-level targets, same-cutoff batches and the
  linked forest.
- `src/models/twotower.py`, `src/train_twotower.py`, `src/helpers/rec_helper.py`: two-tower
  recommendation head and the shared recommendation loaders.
- `src/models/idgnn.py`, `src/train_idgnn.py`: ID-GNN recommendation head on TVE's backbone,
  adapted from RelBench v1.1.0 `examples/idgnn_link.py` (MIT License, Copyright (c) 2023 RelBench
  Team, see `LICENSE.relbench`).
- `src/helpers/basejepa_ft_helper.py`: probing and prediction helpers.
- `src/helpers/metrics_compat.py`: metric compatibility shims.

Files modified in this copy:
- `src/helpers/task_helper.py`: registers the shared pretraining-subsample tasks and patches
  RelBench's RMSE metric for newer scikit-learn.
- `src/helpers/dataset_helper.py`: optional fewer workers for evaluation loaders (`EVAL_NUM_WORKERS`).
- `src/helpers/save_helper.py`: ID embeddings missing from a checkpoint keep their random
  initialisation.
- `src/train_tve.py`: records the repository commit (`GIT_COMMIT`).
- `src/utils/io_utils.py`, `src/utils/log_utils.py`: W&B mode from `WANDB_MODE`, the run directory
  written to `RUN_LOGDIR_FILE` for the job queues, and per-seed result records read by
  `scripts/collect_results.py`.

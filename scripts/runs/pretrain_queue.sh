#!/usr/bin/env bash
# Main pretraining queue: every method uses TVE's released pretraining config
# (81 epochs x 1000 steps on one GPU, batch 512, AdamW lr 1e-3, StepLR x0.1 at epoch 50), the same
# shared subsample of (entity, t) pairs, and its FINAL checkpoint for fine-tuning.
# Runs inside the environment (scripts/dk.sh or scripts/local_env.sh). LOSS selects the JEPA loss.
# Parsed as one block so that editing this file cannot affect a run in progress.
{
set -uo pipefail
source /workspace/scripts/runs/common.sh
cd /workspace/third_party/task-vector-estimation
OUT="${OUT:-/workspace/logs/main}"    # pilots use /workspace/logs/pilot
mkdir -p "$OUT"
LOSS="${LOSS:-cosine}"
ROOTS="${ROOTS:-user}"
export EVAL_NUM_WORKERS=0     # val/test loaders run in the main process

run() {  # name script config
  local name=$1 script=$2 cfg=$3
  if grep -q "^.* $name exit=0 " "$OUT/summary.log" 2>/dev/null; then
    echo "$(date -u +%FT%TZ) $name skipped (already done)" >> "$OUT/summary.log"; return
  fi
  set_commit
  RUN_LOGDIR_FILE="$OUT/logdir_$name.txt" python "src/$script.py" -c "/workspace/configs/rel-hm/$cfg.yaml" \
    --num_runs 1 --num_workers "${PT_WORKERS:-3}" --gpus '[0]' --name "$name" --note "main pretraining" \
    > "$OUT/$name.log" 2>&1
  echo "$(date -u +%FT%TZ) $name exit=$? logdir=$(cat "$OUT/logdir_$name.txt" 2>/dev/null)" >> "$OUT/summary.log"
}

METHODS="${METHODS:-tve1 basejepa forest-control forest-link forest-item forest-full}"   # subset and order of the methods to run
for root in $ROOTS; do
  for method in $METHODS; do
    case "$method" in
      tve1)         run "pt-$root-tve1" train_tve "$root-tve-1-hop" ;;
      basejepa)     run "pt-$root-basejepa" train_basejepa "$root-basejepa-ema-$LOSS" ;;
      # The 2x2 design (linking x item-level targets), customer root only.
      # (also the validation pilots, e.g. forest-item-pilot-t01-g10-d02).
      forest-*)     run "pt-$root-$method" train_basejepa "$root-$method" ;;
      *) echo "$(date -u +%FT%TZ) unknown method $method" >> "$OUT/summary.log" ;;
    esac
  done
done
echo "$(date -u +%FT%TZ) QUEUE DONE" >> "$OUT/summary.log"
exit $?
}

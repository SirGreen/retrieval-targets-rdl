#!/usr/bin/env bash
# Worker of the recommendation fine-tuning queue.
# Several workers can run at once: each takes the first job of the priority list that is neither
# finished nor claimed by another worker and whose pretraining run has finished; jobs whose
# pretraining is still running are retried later. A worker exits when nothing is left to do.
#
# Job list, in priority order: lr 1e-3 before 3e-4; two-tower before ID-GNN; every method.
#   run name  ft-rec-<head>-<method>-lr<lr>   (read by scripts/analyze_rec.py)
#   methods   reference rows as released (depth 2, mixed cutoffs): scratch tve1 basejepa
#             2x2 design (depth 3, same-cutoff batches): control link item full, and scratch3
#             (no pretraining with the settings of the 2x2 design)
#             post hoc: item-noid item-ref scratch3m control-m item-m
# The same budget for every method: all training customers, 3 seeds, two-tower 20 epochs,
# ID-GNN 5 epochs (epochs of at most 1000 steps).
# A failed job keeps its claim (no endless retries): remove $OUT/claim_<name> to run it again.
# Parsed as one block so that editing this file cannot affect a run in progress.
{
set -uo pipefail
source /workspace/scripts/runs/common.sh
cd /workspace/third_party/task-vector-estimation
HEADS="${HEADS:-twotower idgnn}"
METHODS="${METHODS:-control link item full scratch3 scratch tve1 basejepa}"
LRS="${LRS:-0.001 0.0003}"
SEEDS="${SEEDS:-3}"
FRACTION="${FRACTION:-1.0}"
EPOCHS_TWOTOWER="${EPOCHS_TWOTOWER:-20}"
EPOCHS_IDGNN="${EPOCHS_IDGNN:-5}"
WORKERS="${FT_WORKERS:-4}"
PT="${PT:-/workspace/logs/main}"
OUT="${OUT:-/workspace/logs/finetune}"
TAG="${TAG:-}"                       # suffix of the run names (e.g. -f10 for the 10% regime)
CFG=/workspace/configs/rel-hm/ft-rec-128.yaml
ME="worker-$$"
mkdir -p "$OUT"

pt_run() {  # method -> name of its pretraining run ("" = none)
  case "$1" in
    scratch|scratch3|scratch3m) echo "" ;;
    tve1|basejepa) echo "pt-user-$1" ;;
    control|link|item|full|item-noid|item-ref) echo "pt-user-forest-$1" ;;
    control-m|item-m) echo "pt-user-forest-${1%-m}" ;;   # same checkpoints, mixed-cutoff fine-tuning
  esac
}
ckpt_file() { [[ $1 == tve1 ]] && echo epoch81.pth || echo run1-final.pth; }
design() {  # method head -> "gnn_layers same_cutoff link"
  case "$1" in
    scratch|tve1|basejepa|item-ref) echo "0 0 0" ;;   # item-ref: item-level targets, reference settings
    scratch3m) echo "3 0 0" ;;                        # 3 layers, mixed cutoffs, no pretraining
    control-m|item-m) echo "3 0 0" ;;                 # 3 layers, mixed cutoffs, Control / +Item checkpoints
    link|full) [[ $2 == twotower ]] && echo "3 1 1" || echo "3 1 0" ;;
    control|item|item-noid|scratch3) echo "3 1 0" ;;
  esac
}
record() { echo "$(date -u +%FT%TZ) $1 exit=$2 logdir=${3:-} ($ME)" >> "$OUT/summary.log"; }

while true; do
  ran=0; pending=0
  for lr in $LRS; do
    for head in $HEADS; do
      for method in $METHODS; do
        name="ft-rec-$head-$method-lr$lr$TAG"
        [[ -d "$OUT/claim_$name" ]] && continue
        p="$(pt_run "$method")"; ck=()
        if [[ -n "$p" ]]; then
          if ! grep -q " $p exit=0 " "$PT/summary.log" 2>/dev/null; then
            grep -q " $p exit=[1-9]" "$PT/summary.log" 2>/dev/null || pending=1
            continue
          fi
          c="$(cat "$PT/logdir_$p.txt")/$(ckpt_file "$method")"
          if [[ ! -f "$c" ]]; then record "missing-checkpoint-$name" 1; mkdir -p "$OUT/claim_$name"; continue; fi
          ck=(--checkpoint "$c")
        fi
        mkdir "$OUT/claim_$name" 2>/dev/null || continue     # atomic claim
        echo "$ME $(date -u +%FT%TZ)" > "$OUT/claim_$name/owner"
        read -r layers same link <<< "$(design "$method" "$head")"
        epochs=$EPOCHS_TWOTOWER; [[ $head == idgnn ]] && epochs=$EPOCHS_IDGNN
        set_commit
        # One start at a time, and only when the GPU has room (jobs that start together can
        # run out of GPU memory): wait for MIN_FREE_MB of free GPU memory, start the job,
        # and keep the other workers waiting START_HOLD seconds while it allocates its memory.
        # This also keeps start times apart (log directories are named by the start second).
        exec 9>"$OUT/.start.lock"; flock 9
        while true; do
          free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
          [[ "$free" =~ ^[0-9]+$ ]] && (( free >= ${MIN_FREE_MB:-6500} )) && break
          sleep 60
        done
        RUN_LOGDIR_FILE="$OUT/logdir_$name.txt" python "src/train_$head.py" -c "$CFG" \
          --user_fraction "$FRACTION" --gnn_layers "$layers" --same_cutoff "$same" --link "$link" \
          --locality none --lr "$lr" --epochs "$epochs" \
          --num_runs "$SEEDS" --num_workers "$WORKERS" --gpus '[0]' "${ck[@]}" \
          --name "$name" --note "rec $head $method" > "$OUT/$name.log" 2>&1 &
        job=$!
        sleep "${START_HOLD:-600}"
        flock -u 9; exec 9>&-
        wait "$job"
        record "$name" $? "$(cat "$OUT/logdir_$name.txt" 2>/dev/null)"
        ran=1
        break 3      # start again from the top of the priority list
      done
    done
  done
  if (( ran == 0 )); then
    (( pending == 0 )) && break
    sleep 120
  fi
done
record "WORKER-DONE" 0
exit 0
}

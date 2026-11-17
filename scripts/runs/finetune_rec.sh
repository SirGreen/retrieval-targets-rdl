#!/usr/bin/env bash
# Recommendation fine-tuning queue (rel-hm user-item-purchase) for the linked-forest study.
# Every method gets the same head, budget, learning-rate grid and number of seeds; selection is on
# validation MAP (scripts/analyze_rec.py), test is recorded at the selected setting.
#
#   HEADS    twotower (all articles are ranked; primary) and/or idgnn (articles of the
#            customer's sampled neighbourhood; secondary)
#   METHODS  reference rows as released (depth 2, mixed cutoffs): scratch tve1 basejepa
#            2x2 design (depth 3, same-cutoff batches):           control link item full
#            scratch3 = no pretraining with the settings of the 2x2 design
#   The linked cells (link, full) use the linked forest in the customer tower of the two-tower
#   head, in training and evaluation. The ID-GNN head needs disjoint trees and never links.
#
# Usage (inside the environment):
#   HEADS="twotower idgnn" METHODS="scratch tve1 basejepa control link item full" LRS="0.001" \
#   FRACTION=0.1 SEEDS=3 bash /workspace/scripts/runs/finetune_rec.sh
# Parsed as one block so that editing this file cannot affect a run in progress.
{
set -uo pipefail
source /workspace/scripts/runs/common.sh
cd /workspace/third_party/task-vector-estimation
HEADS="${HEADS:-twotower idgnn}"
METHODS="${METHODS:-scratch tve1 basejepa control link item full}"
LRS="${LRS:-0.001}"
SEEDS="${SEEDS:-3}"
FRACTION="${FRACTION:-0.1}"
EPOCHS="${EPOCHS:-10}"
LOCALITY="${LOCALITY:-none}"
WORKERS="${FT_WORKERS:-3}"
TAG="${TAG:-}"                       # optional suffix of the run names (pilots)
PT="${PT:-/workspace/logs/main}"
OUT="${OUT:-/workspace/logs/finetune}"
CFG=/workspace/configs/rel-hm/ft-rec-128.yaml
mkdir -p "$OUT"

ckpt() {  # method -> checkpoint path ("" = no pretraining)
  case "$1" in
    scratch|scratch3) echo "" ;;
    tve1)     echo "$(cat "$PT/logdir_pt-user-tve1.txt")/epoch81.pth" ;;
    basejepa) echo "$(cat "$PT/logdir_pt-user-basejepa.txt")/run1-final.pth" ;;
    control|link|item|full) echo "$(cat "$PT/logdir_pt-user-forest-$1.txt")/run1-final.pth" ;;
    forest-*) echo "$(cat "$PT/logdir_pt-user-$1.txt")/run1-final.pth" ;;   # pilots by run name
    *) echo "unknown" ;;
  esac
}
design() {  # method head -> "gnn_layers same_cutoff link"
  case "$1" in
    scratch|tve1|basejepa) echo "0 0 0" ;;
    link|full|forest-link*|forest-full*) [[ $2 == twotower ]] && echo "3 1 1" || echo "3 1 0" ;;
    control|item|scratch3|forest-*) echo "3 1 0" ;;
  esac
}
done_already() { grep -q " $1 exit=0" "$OUT/summary.log" 2>/dev/null; }
record() { echo "$(date -u +%FT%TZ) $1 exit=$2 logdir=${3:-}" >> "$OUT/summary.log"; }

# WAIT_FOR="pt-user-forest-control ...": start only when these pretraining runs are recorded as
# finished in $PT/summary.log (chained queues); stop if one of them failed.
for w in ${WAIT_FOR:-}; do
  until grep -q " $w exit=0 " "$PT/summary.log" 2>/dev/null; do
    if grep -q " $w exit=[1-9]" "$PT/summary.log" 2>/dev/null; then record "wait-failed-$w" 1; exit 1; fi
    sleep 60
  done
done

for head in $HEADS; do
  for method in $METHODS; do
    c="$(ckpt "$method")"
    if [[ "$c" == unknown ]]; then record "unknown-method-$method" 1; continue; fi
    if [[ -n "$c" && ! -f "$c" ]]; then record "missing-checkpoint-$method" 1; continue; fi
    ck=(); [[ -n "$c" ]] && ck=(--checkpoint "$c")
    read -r layers same link <<< "$(design "$method" "$head")"
    for lr in $LRS; do
      name="ft-rec-$head-$method-lr$lr$TAG"
      done_already "$name" && continue
      set_commit
      RUN_LOGDIR_FILE="$OUT/logdir_$name.txt" python "src/train_$head.py" -c "$CFG" \
        --user_fraction "$FRACTION" --gnn_layers "$layers" --same_cutoff "$same" --link "$link" \
        --locality "$LOCALITY" --lr "$lr" --epochs "$EPOCHS" \
        --num_runs "$SEEDS" --num_workers "$WORKERS" --gpus '[0]' "${ck[@]}" \
        --name "$name" --note "rec $head $method" > "$OUT/$name.log" 2>&1
      record "$name" $? "$(cat "$OUT/logdir_$name.txt" 2>/dev/null)"
    done
  done
done
record "QUEUE-DONE-$(echo "$HEADS" | tr ' ' '+')-$(echo "$METHODS" | tr ' ' '+')" 0
exit $?
}

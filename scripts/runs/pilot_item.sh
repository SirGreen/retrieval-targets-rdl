#!/usr/bin/env bash
# Validation pilots of the item-level loss: tau_c, gamma, ID dropout.
# For every pilot config: short pretraining of the item cell (10 x 1000 steps), then two-tower
# fine-tuning with one seed. The choice is made on VALIDATION MAP only
# (scripts/pilot_summary.py prints validation metrics and nothing else).
#
# Usage (inside the environment):
#   PILOTS="forest-item-pilot-t005-g10-d02 forest-item-pilot-t01-g10-d02 forest-item-pilot-t02-g10-d02" \
#     bash /workspace/scripts/runs/pilot_item.sh
# Parsed as one block so that editing this file cannot affect a run in progress.
{
set -uo pipefail
PILOTS="${PILOTS:-forest-item-pilot-t005-g10-d02 forest-item-pilot-t01-g10-d02 forest-item-pilot-t02-g10-d02 forest-item-pilot-t005-g05-d02 forest-item-pilot-t005-g10-d05}"
for p in $PILOTS; do
  OUT=/workspace/logs/pilot ROOTS=user LOSS=cosine METHODS="$p" bash /workspace/scripts/runs/pretrain_queue.sh
  PT=/workspace/logs/pilot OUT=/workspace/logs/pilot_ft HEADS="${HEADS:-twotower}" METHODS="$p" SEEDS=1 \
    LRS="${LRS:-0.001}" FRACTION="${FRACTION:-0.1}" TAG="-pilot" bash /workspace/scripts/runs/finetune_rec.sh
done
exit 0
}

#!/usr/bin/env bash
# Probes on frozen customer embeddings for the linked-forest study (reference rows and the 2x2 design).
# Waits for the pretraining runs named in WAIT_FOR (see finetune_rec.sh), then extracts the embeddings,
# fits the probes and computes the paired bootstrap intervals.
# Parsed as one block so that editing this file cannot affect a run in progress.
{
set -uo pipefail
source /workspace/scripts/runs/common.sh
cd /workspace/third_party/task-vector-estimation
PT="${PT:-/workspace/logs/main}"
OUT="${OUT:-/workspace/logs/probes}"
METHODS="${METHODS:-scratch tve1 basejepa control link item full}"
mkdir -p "$OUT"
for w in ${WAIT_FOR:-}; do
  until grep -q " $w exit=0 " "$PT/summary.log" 2>/dev/null; do
    if grep -q " $w exit=[1-9]" "$PT/summary.log" 2>/dev/null; then echo "$(date -u +%FT%TZ) wait-failed-$w" >> "$OUT/summary.log"; exit 1; fi
    sleep 60
  done
done
set_commit
echo "$(date -u +%FT%TZ) probes start commit=$GIT_COMMIT methods=$METHODS" >> "$OUT/summary.log"
# shellcheck disable=SC2086
python /workspace/scripts/probes/extract_embeddings.py --methods $METHODS > "$OUT/extract.log" 2>&1
echo "$(date -u +%FT%TZ) extract exit=$?" >> "$OUT/summary.log"
python /workspace/scripts/probes/run_probes.py > "$OUT/run_probes.log" 2>&1
echo "$(date -u +%FT%TZ) run_probes exit=$?" >> "$OUT/summary.log"
python /workspace/scripts/probes/bootstrap_probes.py > "$OUT/bootstrap.log" 2>&1
echo "$(date -u +%FT%TZ) bootstrap exit=$?" >> "$OUT/summary.log"
echo "$(date -u +%FT%TZ) PROBES-DONE" >> "$OUT/summary.log"
exit 0
}

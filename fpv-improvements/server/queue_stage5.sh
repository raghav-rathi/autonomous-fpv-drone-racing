#!/usr/bin/env bash
# Perception pipeline on the synthetic renderer (README: "Synthetic renderer" rows), closed loop with the detector.
# Flights are those of the README: random tracks seed 7000 batch 2048; six layouts seed 7020, 2048 each.
#
#   queue_stage5.sh OUT PART [extra eval_stage5.py arguments, e.g. --est v6]
#   OUT   directory under runs/ for the result JSONs (records go to OUT/rec)
#   PART  random (random 0:2048) | layouts512 (each layout 0:512) | layouts_rest (each layout 512:2048)
#         | BLOCK:FROM:TO (one block or "layouts" for all six, in slices of 256, e.g. random:0:1024, layouts:0:256)
#
# One call of eval_stage5.py flies 256 flights: the rollout needs about 17 GB + 22 MB per flight of GPU memory
# (2,048 flights: 58 GB, 512: 24.6 GB) and a 4090 has 24 GB. Slices are pooled afterwards (pool_stage5.py).
# The queue stops at the first slice that fails, so a GPU fault cannot turn into hours of CPU fallback.
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
OUT=$1; PART=$2; shift 2
EXTRA=("$@")
LAYOUTS="circuit clockwise figure8 slalom climb_dive sprint_hairpin"
run() { # block from
  local block=$1 from=$2 name="a$2"
  if [ -f "$OUT/${block}_$name.json" ]; then echo "[queue] skip $block $from (done)"; return 0; fi
  echo "[queue] $(date '+%T') $block $from:$((from + 256))"
  $PY scripts/eval_stage5.py run --block "$block" --idx "$from:$((from + 256))" --name "$name" --out "$OUT" \
    --rec-dir "$OUT/rec" "${EXTRA[@]}" 2>&1 | grep -E '^\[|Error|error|RESOURCE'
  [ -f "$OUT/${block}_$name.json" ] || { echo "[queue] FAILED $block $from, stopping"; exit 1; }
}
slices() { # block from to
  for ((a = $2; a < $3; a += 256)); do run "$1" "$a"; done
}
case "$PART" in
  random) slices random 0 2048 ;;
  layouts512) for l in $LAYOUTS; do slices "$l" 0 512; done ;;
  layouts_rest) for l in $LAYOUTS; do slices "$l" 512 2048; done ;;
  *:*:*)
    IFS=: read -r blk from to <<< "$PART"
    if [ "$blk" = layouts ]; then for l in $LAYOUTS; do slices "$l" "$from" "$to"; done; else slices "$blk" "$from" "$to"; fi ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo "[queue] $(date '+%T') done"

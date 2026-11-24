#!/usr/bin/env bash
# Belief traces (scripts/diag_belief.py) of the three hard tracks under the published estimator and under v6, on the
# same 2,048 episodes, plus the failure sheets and statistics drawn from them.
#   diag_v6.sh [CONDITIONS]      default "x1 perfect"
# Output: runs/exp/diag/<track>_<condition>_<base|v6>.npz, _stats.json, _sheet.png
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
OUT=runs/exp/diag
mkdir -p $OUT
for cond in ${1:-x1 perfect}; do
  for block in figure8 slalom climb_dive; do
    for est in v6 base; do
      f=$OUT/${block}_${cond}_${est}
      if [ ! -f $f.npz ]; then
        echo "[diag] $(date '+%T') $block $cond $est"
        if [ $est = v6 ]; then
          $PY scripts/diag_belief.py --block $block --cond $cond --est v6 --out $f.npz 2>&1 | grep -E "wrote|Error|error|RESOURCE"
        else
          $PY scripts/diag_belief.py --block $block --cond $cond --out $f.npz 2>&1 | grep -E "wrote|Error|error|RESOURCE"
        fi
      fi
      [ -f $f.npz ] || { echo "[diag] FAILED $f"; exit 1; }
      [ -f ${f}_stats.json ] || JAX_PLATFORMS=cpu $PY scripts/diag_belief_plot.py $f.npz --out $f 2>&1 | tail -n 2
    done
  done
done
echo "[diag] $(date '+%T') done"

#!/usr/bin/env bash
# Belief traces of the split-S with its own published policy, on the flights of scripts/acro_est.py (seed 7100,
# 2,048), under v6 and under v6 with the course-order prior of round 3 (order_weight=0.15), and the flights the
# prior loses.
#   diag_acro.sh [CONDITIONS]     default "perfect x1"
# Output: runs/exp/diag_acro/split_s_<condition>_<v6|order>.npz, split_s_<condition>_order_lost_stats.json, _sheet.png
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
OUT=runs/exp/diag_acro
POL=runs/percep/policy/train/est_acro_v5/ckpt_eval1.pkl
mkdir -p $OUT
for cond in ${1:-perfect x1}; do
  for v in v6 order; do
    f=$OUT/split_s_${cond}_$v
    [ -f $f.npz ] && continue
    est=(v6); [ $v = order ] && est+=(order_weight=0.15)
    echo "[acro-diag] $(date '+%T') $cond $v"
    $PY scripts/diag_belief.py --acro --policy $POL --block random --seed 7100 --episodes 2048 --cond $cond \
      --est "${est[@]}" --out $f.npz 2>&1 | grep -E "wrote|Error|error|RESOURCE"
    [ -f $f.npz ] || { echo "[acro-diag] FAILED $f"; exit 1; }
  done
  # the same flights as the noise-model runs: v6 (runs/exp/acro/v6) and v6 + the prior (candidate T1 of round 4)
  $PY - "$cond" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
cond = sys.argv[1]
for v, ref in (("v6", "runs/exp/acro/v6"), ("order", "runs/exp/acro_iter3/t1")):
    f = Path(ref) / f"acro_est_{cond}.json"
    if f.exists():
        gates = np.array(json.loads(f.read_text())["per_flight"]["gates"])
        same = np.load(f"runs/exp/diag_acro/split_s_{cond}_{v}.npz")["passed"].sum(0) == gates
        print(f"[acro-diag] {cond} {v}: {same.sum()} of {same.size} flights pass as many gates as in {f}")
EOF
  JAX_PLATFORMS=cpu $PY scripts/diag_belief_plot.py $OUT/split_s_${cond}_order.npz --completed-by $OUT/split_s_${cond}_v6.npz \
    --out $OUT/split_s_${cond}_order_lost 2>&1 | grep -E '"failed"|wrote|Error'
done
echo "[acro-diag] $(date '+%T') done"

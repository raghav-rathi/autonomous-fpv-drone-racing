#!/usr/bin/env bash
# Belief traces of the flights v6 and the published estimator end differently at noise x1, the flights of
# runs/exp/stage4/{base,v6}/eval_x1.json (random tracks: seed 7000; the six layouts: one batch, seed 7020).
# scripts/diag_belief.py flies each whole batch and keeps those flights, scripts/diag_belief_plot.py describes the
# flights each estimator loses against the other, scripts/diag_pair.py how those flights start.
#   diag_lost.sh
# Output: runs/exp/diag_lost/<random|layouts>_x1_<base|v6>.npz, <..>_lost_stats.json, <..>_lost_sheet.png, <..>_pair.json
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
OUT=runs/exp/diag_lost
mkdir -p $OUT
for block in random layouts; do
  flights=$($PY - "$block" <<'EOF'
import json, sys
a, b = (json.load(open(f"runs/exp/stage4/{r}/eval_x1.json")) for r in ("base", "v6"))
pick = (lambda r: [r["random"]]) if sys.argv[1] == "random" else (lambda r: list(r["scenarios"].values()))
idx, off = [], 0
for ra, rb in zip(pick(a), pick(b)):
    ga, gb = ra["per_flight"]["gates"], rb["per_flight"]["gates"]
    idx += [off + i for i, (x, y) in enumerate(zip(ga, gb)) if (x >= 18) != (y >= 18)]
    off += len(ga)
print(",".join(map(str, idx)))
EOF
)
  [ -n "$flights" ] || { echo "[lost] no flights for $block"; exit 1; }
  for est in base v6; do
    f=$OUT/${block}_x1_$est
    [ -f $f.npz ] && continue
    echo "[lost] $(date '+%T') $block $est: $(echo "$flights" | tr ',' '\n' | wc -l) flights"
    args=(--block $block --cond x1 --flights "$flights" --out $f.npz)
    [ $est = v6 ] && args+=(--est v6)
    $PY scripts/diag_belief.py "${args[@]}" 2>&1 | grep -E "wrote|Error|error|RESOURCE"
    [ -f $f.npz ] || { echo "[lost] FAILED $f"; exit 1; }
  done
  # the traces are of the evaluated flights only if every kept flight passes as many gates as in eval_x1.json
  $PY - "$block" <<'EOF'
import json, sys
import numpy as np
block = sys.argv[1]
for est in ("base", "v6"):
    z = np.load(f"runs/exp/diag_lost/{block}_x1_{est}.npz")
    r = json.load(open(f"runs/exp/stage4/{est}/eval_x1.json"))
    per = [r["random"]] if block == "random" else list(r["scenarios"].values())
    gates = np.concatenate([p["per_flight"]["gates"] for p in per])
    same = z["passed"].sum(0) == gates[z["flight_idx"]]
    print(f"[lost] {block} {est}: {same.sum()} of {same.size} traced flights pass as many gates as in eval_x1.json")
EOF
  for est in base v6; do
    other=v6; [ $est = v6 ] && other=base
    JAX_PLATFORMS=cpu $PY scripts/diag_belief_plot.py $OUT/${block}_x1_$est.npz --completed-by $OUT/${block}_x1_$other.npz \
      --out $OUT/${block}_x1_${est}_lost 2>&1 | grep -E '"failed"|wrote|Error'
  done
  [ $block = layouts ] && JAX_PLATFORMS=cpu $PY scripts/diag_belief_plot.py $OUT/layouts_x1_v6.npz \
    --completed-by $OUT/layouts_x1_base.npz --layout climb_dive --out $OUT/climb_dive_x1_v6_lost 2>&1 | grep -E '"failed"|wrote|Error'
  $PY scripts/diag_pair.py $OUT/${block}_x1_base.npz $OUT/${block}_x1_v6.npz --names base v6 --out $OUT/${block}_x1_pair.json
done
echo "[lost] $(date '+%T') done"

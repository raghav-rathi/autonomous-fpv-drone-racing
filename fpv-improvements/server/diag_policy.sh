#!/usr/bin/env bash
# Belief traces of the climb and dive flown by the published policy and by the policy retrained on v6, both on v6
# (detector noise model, 512 flights of that layout alone, seed 7000 + 20), and how the flights each one completes and
# the other does not start (scripts/diag_pair.py: wrong start, first relock, gates in view).
#   diag_policy.sh
# Output: runs/exp/diag_policy/climb_dive_x1_<pub|p6>.npz, climb_dive_x1_pair.json
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
OUT=runs/exp/diag_policy
mkdir -p $OUT
for p in pub p6; do
  f=$OUT/climb_dive_x1_$p.npz
  [ -f $f ] && continue
  args=(--block climb_dive --cond x1 --episodes 512 --out $f)
  if [ $p = pub ]; then args+=(--policy runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl --est v6)
  else args+=(--policy runs/percep/policy/train/est_rand_v6/ckpt_latest.pkl); fi
  echo "[policy-diag] $(date '+%T') $p"
  $PY scripts/diag_belief.py "${args[@]}" 2>&1 | grep -E "wrote|Error|error|RESOURCE"
  [ -f $f ] || { echo "[policy-diag] FAILED $f"; exit 1; }
done
$PY scripts/diag_pair.py $OUT/climb_dive_x1_pub.npz $OUT/climb_dive_x1_p6.npz --names published retrained --out $OUT/climb_dive_x1_pair.json
echo "[policy-diag] $(date '+%T') done"

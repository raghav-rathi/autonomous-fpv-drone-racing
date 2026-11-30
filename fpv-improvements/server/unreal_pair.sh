#!/usr/bin/env bash
# The same randomised flights in Unreal (Project AirSim Blocks, 4 instances on GPU 0) on the published estimator and
# on v6: published detector and policy, the flights of the published run (stage-4 batch, layout seed 7020).
#   unreal_pair.sh BLOCK [IDX] [TAG]   BLOCK = slalom | figure8 | climb_dive | ... | split_s     IDX default 0:24
# Results: runs/exp/unreal/<base|v6><TAG>/<BLOCK>.json (per-flight outcomes) and rec/<BLOCK>_*.npz (flight records).
# TAG keeps a second set of flights of the same track apart, e.g.  unreal_pair.sh slalom 24:72 _more
# The split-S flights come from a batch of 32, as in the published run; ACRO_BATCH=256 draws a larger batch (other
# flights, the same for both estimators) for more than 32 of them.
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
BLOCK=$1; IDX=${2:-0:24}; TAG=${3:-}
UE='{"gpus":[0],"instances_per_gpu":4,"look":"stock"}'
DET=runs/percep/stage6/det_ft/B_all/ckpt_best.pkl
POL=runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl
EXTRA=()
if [ "$BLOCK" = split_s ]; then  # the acrobatic track has its own policy and detector fine-tune, and a batch of 32
  DET=runs/percep/stage6/det_ft/C_acro/ckpt_best.pkl
  POL=runs/percep/policy/train/est_acro_v5/ckpt_eval1.pkl
  EXTRA=(--acro --batch "${ACRO_BATCH:-32}")
fi
for est in base v6; do
  out=runs/exp/unreal/$est$TAG
  if [ -f "$out/$BLOCK.json" ]; then echo "[unreal] skip $est $BLOCK (done)"; continue; fi
  args=(fly --ue "$UE" --detector "$DET" --policy "$POL" --block "$BLOCK" --idx "$IDX" --out "$out" "${EXTRA[@]}")
  [ "$est" = v6 ] && args+=(--est v6)
  echo "[unreal] $(date '+%T') $est $BLOCK $IDX"
  $PY scripts/stage6_unreal.py "${args[@]}" 2>&1 | grep -E "flights [0-9]|3 laps|Error|error|Traceback|restart"
  [ -f "$out/$BLOCK.json" ] || { echo "[unreal] FAILED $est $BLOCK"; exit 1; }
done
echo "[unreal] $(date '+%T') done $BLOCK"

#!/usr/bin/env bash
# ue_one.sh OUTNAME BLOCK IDX [est overrides...]: one Unreal run of the pipeline (published checkpoints) with an
# estimator variant, on the flights of the published run. Result: runs/exp/unreal/<OUTNAME>/<BLOCK>.json.
#   ue_one.sh v6 slalom 0:24 v6          ue_one.sh base slalom 0:24
# POLICY=<checkpoint> (flat tracks) or ACRO_POLICY=<checkpoint> (split_s) flies another policy; without estimator
# overrides it flies the estimator the checkpoint was trained with.
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
NAME=$1; BLOCK=$2; IDX=$3; shift 3
UE='{"gpus":[0],"instances_per_gpu":4,"look":"stock"}'
DET=runs/percep/stage6/det_ft/B_all/ckpt_best.pkl; POL=${POLICY:-runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl}; EXTRA=()
if [ "$BLOCK" = split_s ]; then DET=runs/percep/stage6/det_ft/C_acro/ckpt_best.pkl; POL=${ACRO_POLICY:-runs/percep/policy/train/est_acro_v5/ckpt_eval1.pkl}; EXTRA=(--acro --batch 32); fi
out=runs/exp/unreal/$NAME
if [ -f "$out/$BLOCK.json" ]; then echo "[unreal] skip $NAME $BLOCK (done)"; exit 0; fi
args=(fly --ue "$UE" --detector "$DET" --policy "$POL" --block "$BLOCK" --idx "$IDX" --out "$out" "${EXTRA[@]}")
[ $# -gt 0 ] && args+=(--est "$@")
echo "[unreal] $(date '+%T') $NAME $BLOCK $IDX est: $*"
$PY scripts/stage6_unreal.py "${args[@]}" 2>&1 | grep -E "flights [0-9]|3 laps|Error|error|Traceback|restart"
[ -f "$out/$BLOCK.json" ] || { echo "[unreal] FAILED $NAME $BLOCK"; exit 1; }

#!/usr/bin/env bash
# Stage-4 evaluations (detection-noise model, no rendering) of estimator configurations with the published policy,
# all on the same episodes (random tracks seed 7000, six layouts seed 7020, 2,048 flights per block).
#
#   stage4_matrix.sh SET [CONDITIONS]     SET = core | cumulative | ablation | known | all     CONDITIONS default perfect,x1
#
# Results: runs/exp/stage4/<name>/eval_<condition>.json (per-flight outcomes included: scripts/compare_runs.py).
# A configuration that already has its result files is skipped; the script stops at the first failure.
# "known": both estimators told the first gate at the start (eval_est.py --known-start; files eval_<condition>_known.json).
# POLICY=<checkpoint> evaluates another policy (default: the published one).
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
POLICY=${POLICY:-runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl}
SET=${1:-core}; CONDS=${2:-perfect,x1}
KNOWN=()  # extra eval_est.py arguments
SUFFIX=""  # of the result files
run() { # name est-overrides...
  local name=$1; shift
  local out=runs/exp/stage4/$name missing=0 c  # c is local: bash would otherwise overwrite the caller's variable of that name
  for c in ${CONDS//,/ }; do [ -f "$out/eval_$c$SUFFIX.json" ] || missing=1; done
  if [ $missing = 0 ]; then echo "[matrix] skip $name$SUFFIX (done)"; return 0; fi
  echo "[matrix] $(date '+%T') $name$SUFFIX: ${*:-published estimator}"
  if [ $# -gt 0 ]; then
    $PY scripts/eval_est.py --policy $POLICY --conditions "$CONDS" --out "$out" "${KNOWN[@]}" --est "$@" 2>&1 | grep -E '^\[|Error|error|RESOURCE'
  else
    $PY scripts/eval_est.py --policy $POLICY --conditions "$CONDS" --out "$out" "${KNOWN[@]}" 2>&1 | grep -E '^\[|Error|error|RESOURCE'
  fi
  for c in ${CONDS//,/ }; do [ -f "$out/eval_$c$SUFFIX.json" ] || { echo "[matrix] FAILED $name ($c), stopping"; exit 1; }; done
}
core() {
  run base
  run v6 v6
}
cumulative() { # the v6 options added one at a time, in this order; the last step is v6 itself (core)
  local c="size_range=angular"; run c01_range $c
  c="$c tilt_fast=True tilt_full_frames=20"; run c02_tilt $c
  c="$c fit_weight=0.3"; run c03_fit $c
  c="$c next_seen_weight=0.3"; run c04_seen $c
  c="$c anchor_range=8.0"; run c05_anchors $c
  c="$c entry_weight=0.4"; run c06_entry $c
  c="$c reloc_evidence=10.0"; run c07_evidence $c
  c="$c pass_dir=True"; run c08_direction $c
  c="$c scur_rigid=True"; run c09_rigid $c
}
ablation() { # v6 with one option off
  run m_range v6 size_range=edge_px
  run m_tilt v6 tilt_fast=False
  run m_fit v6 fit_weight=0.0
  run m_seen v6 next_seen_weight=0.0
  run m_anchors v6 anchor_range=0.0
  run m_entry v6 entry_weight=0.0
  run m_evidence v6 reloc_evidence=0.0
  run m_direction v6 pass_dir=False
  run m_rigid v6 scur_rigid=False
  run m_stall v6 stall_steps=0
}
case "$SET" in
  core) core ;;
  cumulative) cumulative ;;
  ablation) ablation ;;
  known) KNOWN=(--known-start); SUFFIX=_known; core ;;
  one) shift 2; run "$@" ;;  # stage4_matrix.sh one CONDITIONS NAME [estimator overrides...]
  all) core; cumulative; ablation ;;
  *) echo "unknown set $SET"; exit 2 ;;
esac
echo "[matrix] $(date '+%T') done"

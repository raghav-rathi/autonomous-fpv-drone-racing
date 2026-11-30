#!/usr/bin/env bash
# Noise-model evaluations of estimator configurations on the split-S track with its own published policy
# (scripts/acro_est.py: the checkpoint's episodes, 2,048 flights, the same for every configuration).
#
#   acro_matrix.sh SET [CONDITIONS]     SET = core | ablation | one     CONDITIONS default perfect,x1
#   acro_matrix.sh one CONDITIONS NAME [estimator overrides...]
#
# Results: runs/exp/acro/<name>/acro_est_<condition>.json (per-flight outcomes included: scripts/compare_runs.py).
# POLICY=<checkpoint> evaluates another split-S policy (default: the published one).
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
POLICY=${POLICY:-runs/percep/policy/train/est_acro_v5/ckpt_eval1.pkl}
SET=${1:-core}; CONDS=${2:-perfect,x1}
run() { # name est-overrides...
  local name=$1; shift
  local out=runs/exp/acro/$name missing=0 c
  for c in ${CONDS//,/ }; do [ -f "$out/acro_est_$c.json" ] || missing=1; done
  if [ $missing = 0 ]; then echo "[acro] skip $name (done)"; return 0; fi
  echo "[acro] $(date '+%T') $name: ${*:-published estimator}"
  if [ $# -gt 0 ]; then
    $PY scripts/acro_est.py --policy $POLICY --conditions "$CONDS" --episodes 2048 --out "$out" --est "$@" 2>&1 | grep -E '^\[[a-z0-9]+\] +split|crash phase|Error|error|RESOURCE'
  else
    $PY scripts/acro_est.py --policy $POLICY --conditions "$CONDS" --episodes 2048 --out "$out" 2>&1 | grep -E '^\[[a-z0-9]+\] +split|crash phase|Error|error|RESOURCE'
  fi
  for c in ${CONDS//,/ }; do [ -f "$out/acro_est_$c.json" ] || { echo "[acro] FAILED $name ($c), stopping"; exit 1; }; done
}
case "$SET" in
  core) run base; run v6 v6 ;;
  ablation)  # v6 with one option off
    run m_range v6 size_range=edge_px
    run m_tilt v6 tilt_fast=False
    run m_order v6 order_weight=0.0
    run m_fit v6 fit_weight=0.0
    run m_seen v6 next_seen_weight=0.0
    run m_anchors v6 anchor_range=0.0
    run m_entry v6 entry_weight=0.0
    run m_evidence v6 reloc_evidence=0.0
    run m_direction v6 pass_dir=False
    run m_rigid v6 scur_rigid=False
    run m_stall v6 stall_steps=0 ;;
  one) shift 2; run "$@" ;;
  *) echo "unknown set $SET"; exit 2 ;;
esac
echo "[acro] $(date '+%T') done"

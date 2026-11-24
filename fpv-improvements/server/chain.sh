#!/usr/bin/env bash
# chain.sh STEP...   Run several queue steps one after the other inside one GPU job, in the order given, and stop
# at the first that fails. A step is one quoted command line, run from the work folder's bin/, e.g.
#   bin/job chain1 -- $FPVW/bin/chain.sh "queue_stage5.sh runs/exp/stage5/base random:0:1024" "unreal_pair.sh figure8"
# (bin/job takes the GPU lock once for the whole chain, which fixes the order; separate jobs race for the lock.)
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
for step in "$@"; do
  echo "[chain] $(date '+%T') $step"
  # shellcheck disable=SC2086
  if [[ "$step" == py\ * ]]; then (cd "$FPVW/src/fpv-racing" && $PY ${step#py }); else "$FPVW"/bin/$step; fi
  rc=$?
  if [ $rc -ne 0 ]; then echo "[chain] step failed with $rc, stopping: $step"; exit $rc; fi
done
echo "[chain] $(date '+%T') all done"

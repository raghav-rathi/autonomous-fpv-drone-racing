#!/usr/bin/env bash
# Run on the laptop, from the folder that holds fpv-improvements/: copy result files (JSON, PNG, JPG, MP4) from the
# server's work folder into fpv-improvements/results/, where the report builder reads them, and the policies trained
# on v6 (config, training log, final checkpoint) into results/train/.
#   fpv-improvements/server/pull.sh
set -euo pipefail
H=${FPV_HOST:?set FPV_HOST to user@host of the GPU server}
F=${FPVW:?set FPVW to the work folder on the GPU server}
R=fpv-improvements/results
mkdir -p "$R/exp" "$R/repro"
rsync -a -e ssh --prune-empty-dirs --include '*/' --include '*.json' --include '*.png' --include '*.jpg' --include '*.mp4' \
  --exclude '*' "$H:$F/runs/exp/" "$R/exp/"
rsync -a -e ssh "$H:$F/runs/repro/teacher_random/eval.json" "$R/repro/teacher_random.json" || echo "no teacher_random/eval.json"
rsync -a -e ssh "$H:$F/runs/repro/teacher_circuit/eval.json" "$R/repro/teacher_circuit.json" || echo "no teacher_circuit/eval.json"
for n in est_rand_v6 est_acro_v6; do
  T=$F/runs/percep/policy/train/$n
  if ssh "$H" "test -f $T/DONE" < /dev/null; then
    mkdir -p "$R/train/$n"
    rsync -a -e ssh "$H:$T/config.json" "$H:$T/metrics.jsonl" "$H:$T/ckpt_latest.pkl" "$R/train/$n/"
  else
    echo "no finished $n"
  fi
done
find "$R" -type f | wc -l
du -sh "$R"

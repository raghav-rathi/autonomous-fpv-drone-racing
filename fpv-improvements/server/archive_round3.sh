#!/usr/bin/env bash
# archive_round3.sh DIR
# The v6 preset changed after the split-S check (round 4). Move every result made with the round-3 preset from
# DIR (runs/exp on the server, results/exp on the laptop) to *_iter3 folders next to it. Runs of the published
# estimator stay where they are: they are compared with the new preset's runs on the same flights.
set -euo pipefail
cd "$1"
mv_to() { # destination, sources...
  local dst=$1; shift
  mkdir -p "$dst"
  for s in "$@"; do [ -e "$s" ] && mv "$s" "$dst/" || true; done
}
mv_to stage4_iter3 stage4/v6 stage4/m_* stage4/c0* stage4/v6_ev5 stage4/v6_ofl stage4/v6_t1 stage4/v6_t2
mv_to acro_iter3 acro/v6 acro/m_* acro/ofl acro/t1 acro/t2
mv_to unreal_iter3 unreal/v6 unreal/v6_more unreal/v6b unreal/t_notilt unreal/t_nofull unreal/t1 unreal/t2 unreal/split_s_crashes.json
mv_to stage5_iter3 stage5/v6
mv_to diag_iter3 diag/*_v6*
mv_to latency_iter3 latency/bench_v6.json
[ -d replay ] && mv replay replay_iter3
[ -d video ] && mv video video_iter3
ls

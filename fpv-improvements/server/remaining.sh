#!/usr/bin/env bash
# The open items of the report, in the order they run, as one GPU job:
#   bin/job remaining -- $FPVW/bin/remaining.sh
# Every step skips work whose results exist and the script stops at the first failure, so after a GPU fault the
# same command carries on where it stopped.
set -euo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
B=$FPVW/bin
G=runs/percep/policy/train
echo "[remaining] $(date '+%F %T') start"

# 1. a faster relock (reloc_evidence 5 instead of 10), and traces of the flights v6 loses and of the split-S dive
$B/stage4_matrix.sh one x1 v6_ev5 v6 reloc_evidence=5.0
$B/acro_matrix.sh one perfect,x1 v6_ev5 v6 reloc_evidence=5.0
$B/diag_lost.sh
$B/diag_acro.sh

# 2. the general policy retrained on v6 ("p6"), on the flights of every level
$B/train_v6.sh rand
POLICY=$G/est_rand_v6/ckpt_latest.pkl $B/stage4_matrix.sh one perfect,x1,x2 p6
$B/queue_stage5.sh runs/exp/stage5/p6 random:0:1024 --policy $G/est_rand_v6/ckpt_latest.pkl
POLICY=$G/est_rand_v6/ckpt_latest.pkl $B/ue_one.sh p6 slalom 0:48
POLICY=$G/est_rand_v6/ckpt_latest.pkl $B/ue_one.sh p6 figure8 0:24

# 3. the split-S policy retrained on v6
$B/train_v6.sh acro
POLICY=$G/est_acro_v6/ckpt_latest.pkl $B/acro_matrix.sh one perfect,x1 p6
ACRO_POLICY=$G/est_acro_v6/ckpt_latest.pkl $B/ue_one.sh p6 split_s 0:24

# 4. Unreal, 240 flights per track: the published estimator and v6 on the same flights
$B/unreal_pair.sh slalom 48:240 _big
$B/unreal_pair.sh figure8 24:240 _big
ACRO_BATCH=256 $B/unreal_pair.sh split_s 0:240 _big

# 5. synthetic renderer: the other 1,024 of the README's 2,048 random tracks, and 512 flights of each named layout
$B/queue_stage5.sh runs/exp/stage5/base random:1024:2048
$B/queue_stage5.sh runs/exp/stage5/v6 random:1024:2048 --est v6
$B/queue_stage5.sh runs/exp/stage5/base layouts:0:512
$B/queue_stage5.sh runs/exp/stage5/v6 layouts:0:512 --est v6

echo "[remaining] $(date '+%F %T') all done"

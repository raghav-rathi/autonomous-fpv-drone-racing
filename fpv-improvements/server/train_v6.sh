#!/usr/bin/env bash
# Retrain a published est-policy on the v6 estimator with its published recipe (the argv in config.json of the model
# page's checkpoint): the same teacher warm start, seed, PPO settings and estimator options, plus --est v6.
#   train_v6.sh rand    est_rand_v6: train_est.py --variant rand --seed 407, 2.5e9 steps (9,536 iterations)
#   train_v6.sh acro    est_acro_v6: train_est_acro.py --w-invert 0.2, seed 410, the 1.8e9-step schedule stopped at
#                       iteration 2,200, where the published ckpt_eval1.pkl was taken
# Output: runs/percep/policy/train/est_<rand|acro>_v6/ (DONE once complete), log logs/train_est_<rand|acro>_v6.log.
# A run cut short starts again from the warm start: train_est.py cannot resume its learning-rate schedule.
set -uo pipefail
. "${FPVW:?set FPVW to the work folder on the GPU server}/env.sh"
cd "$FPVW/src/fpv-racing"
G=runs/percep/policy/train
case "${1:-}" in
  rand) name=est_rand_v6
        cmd=(scripts/train_est.py --variant rand --name $name --seed 407 --set ppo.total_steps=2.5e9
             est.place_mem_w=0.3 est.rescue_after_next=False --est v6) ;;
  acro) name=est_acro_v6
        cmd=(scripts/train_est_acro.py --w-invert 0.2 -- --variant rand --name $name --seed 410
             --init runs/teacher/acro/ss_inv20/ckpt_latest.pkl --set ppo.total_steps=1.8e9 est.place_mem_w=0.3
             est.rescue_after_next=False est.geo_past_dz=1.0 --est v6 --max-iters 2200) ;;
  *) echo "train_v6.sh rand|acro"; exit 2 ;;
esac
if [ -f "$G/$name/DONE" ]; then echo "[train] skip $name (done)"; exit 0; fi
rm -rf "${G:?}/${name:?}"
log="$FPVW/logs/train_$name.log"
echo "[train] $(date '+%T') $name, log $log"
$PY "${cmd[@]}" > "$log" 2>&1
rc=$?
grep -E "iterations x|compiled|done in" "$log"
if [ $rc -ne 0 ] || ! grep -q "done in" "$log"; then tail -n 5 "$log"; echo "[train] FAILED $name ($rc)"; exit 1; fi
touch "$G/$name/DONE"
echo "[train] $(date '+%T') $name done"

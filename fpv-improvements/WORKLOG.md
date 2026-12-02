# Work log: fpv-racing on the GPU server

Working notes for the report. Times are server time (EST), 2026-11-22 unless dated.

## Server

- `ssh $FPV_HOST`, work folder `$FPVW` (env.sh, bin/, venv/, src/fpv-racing, hf/, runs/, logs/).
- Local helpers: `fpv-improvements/server/` (job, jobwait, queue_stage5.sh, airsim_smoke.py, debug_first_lock.py) synced to `$FPVW/bin`.
- Hardware: Threadripper PRO 5955WX (32 threads), 125 GB RAM, 2x RTX 4090. Python 3.12.16 via uv, jax 0.12.1 (cuda12), flax 0.12.12, optax 0.2.9, crazyflow 0.4.0, mujoco 4.0.1.
- Unreal: Project AirSim Blocks 1.0.1 under `$FPVW/airsim`; smoke test rendered the circuit, 1 instance, 9.6 s start, 25.9 frames/s closed loop.
- 16:27:56 GPU 1 (PCI 42:00) Xid 79 "fallen off the bus" while both GPUs ran my jobs. Same Xid on the same card 14 times before in the kernel log, the first on Aug 20 (latest Oct 26 x2, Oct 27, Nov 5). cuInit returned 999 on both cards afterwards.
- My two queued jobs fell back to CPU and held ~25 cores for 28 min before I killed them.
- 18:56 `sudo systemctl reboot` (approved by the owner). The machine did not come back: ping answers, every TCP port closed. Needs a power cycle. Owner: "it will be back tomorrow", no report until then.
- Rules from the owner: GPU 0 only, one heavy job at a time, stay off GPU 1 even after a reboot.
- `logs/pre_reboot_state.txt` on the server lists the hand-started servers that will not restart by themselves.

## Reproduced before the fault (all on the server)

- Circuit teacher (`runs/repro/teacher_circuit/eval.json`, seed 1000): 100 % three laps of 4,096, lap 4.60 s, 4.19 m/s, recovery 0.8962 (published 0.8965), stick noise 0.2 -> 0.040 crashes per flight-minute (README: 0.04).
- Random-track teacher (`runs/repro/teacher_random`, seed 7000, --records): ran to the end, numbers not yet compared.
- Perception pipeline, stage 4 (noise model, 2,048 flights per block, seed 7000 / 7020), published policy + estimator:

  | block | perfect | x1 | x1 crash |
  |---|---|---|---|
  | random | 95.75 | 92.48 | 5.9 |
  | circuit | 99.2 | 98.2 | 1.7 |
  | clockwise | 99.6 | 98.0 | 2.1 |
  | figure8 | 89.9 | 80.1 | 19.6 |
  | slalom | 90.3 | 79.3 | 13.5 |
  | climb_dive | 92.0 | 85.3 | 15.4 |
  | sprint_hairpin | 97.6 | 91.9 | 6.0 |

  x2 random 83.2, x4 32.9, drop 66.2. Files pulled to `fpv-improvements/results/stage4_base/`.
- Stage 5 smoke (real detector on rendered frames), random 0:256: 91.8 % three laps, 5.5 % crash, lap 6.14 s (README: 93.8 %, 4.6 %, 6.14 s on 2,048).
- Stage 5 memory: 2,048 flights need 58 GB, 512 need 24.6 GB, 256 fit a 4090.

## Diagnosis (stage-4 traces, `scripts/diag_belief.py`)

- Crashes with the next gate shown in the wrong place in the 0.5 s before: figure8 192 of 206 (perfect) and 392 of 415 (x1), slalom 57 of 71 and 212 of 253, climb_dive 180 of 188 and 273 of 291. That is 80 to 96 %.
- figure8 perfect: 212 failures of 2,048; 93 % had a wrong list index at step 0 (33 % of all flights). Index right at start: 1.0 % fail. Shift 5: 559 flights, 22 % fail. Shift 2: 64 flights, 78 % fail.
- Failures cluster after exactly 2 gates (102) or at the first lock (84); crash time p50 2.98 s.
- climb_dive perfect: 191 failures, 136 on the ground, 97 % index-wrong at start.
- slalom perfect: 198 failures, 127 are not crashes (30 s in the air, too few gates), 74 of those pass no gate. On the sheet flights 0, 58, 140 stand in front of G4 with the next gate right and the gate after next shown in the wrong place.
- Sheets and stats: `fpv-improvements/results/diag/`.

## Root causes found in the code

1. `geometry.gate_pose` size-based range uses the longest PIXEL edge: off-axis gates read up to 41 % too near with exact corners (-18 % at 50-60 deg). `scripts/check_size_range.py`.
2. Estimator starts level, spawn tilt up to 8.6 deg per axis, tilt filter gain 0.05 per frame from in-plane up edges only: a gate 5 m ahead shown up to 0.75 m too high or low for 1-2 s.
3. First lock takes the first of several equal-score hypotheses (two gates in view fit many label pairs). Gates look the same from both sides: the figure-8 maps onto itself turned by 180 deg; the climb-and-dive stadium too, except for heights.
4. Only detections nearer than 3.55 m can anchor a hypothesis: no relocalisation on the first second of a long leg.
5. Belief is scored on its own tracked poses, so a wrong labelling that matches every detection is never questioned.
6. Standoff: the policy holds still when shown an unseen next gate or a wrong gate after next, and at a standstill no published rule changes the belief. Kinematic bench, drone held still 4 s in front of a start gate (16 gate-shift draws each): climb_dive G4 next gate untracked in 9 of 16, slalom G4 gate after next over 1 m off in 7 of 16 (closed loop: 127 non-crash failures on the slalom).

## Fixes (all off by default, `--est v6` turns them on)

Final preset (after round 4, below): `size_range=angular`, `tilt_fast` + `tilt_full_frames=20` (+ `sig_tilt_m=0.03`:
the Kalman tilt states are told about the direct correction, else they take part of it back at the second frame),
`fit_weight=0.3`, `next_seen_weight=0.3`, `anchor_range=8`, `entry_weight=0.4`, `reloc_evidence=10`, `pass_dir`,
`scur_rigid`, `stall_steps=30`. `order_weight` exists as an option but is not in the preset.
Default config verified bit-identical to git HEAD on 72 noisy kinematic flights x 302 steps (`tests/identity_check.py`), rechecked after every change.

Kinematic bench with the final preset (480 flights, shifted gates, 10 deg tilt at start, open loop, 0.15 px noise,
2 % misses), share of flights with a 0.3 s wrong-pose spell, fixes added in this order: v5 27.7 % -> range 19.6 ->
tilt 9.4 -> fit 3.3 -> seen 3.3 -> anchors 1.7 -> entry 1.7 -> evidence 1.5 -> direction 1.5 -> rigid 0.8 -> stall 0.8.
Wrong-pose steps 6.53 % -> 0.36 %. One fix removed from the full set: range 5.4 %, tilt 11.5, fit 2.1, anchors 2.1,
seen 1.5, rigid 1.5, evidence 1.0, entry / direction / stall 0.8 (full set 0.8). Entry and stall do not show on this
bench; they came from closed loop. Heavier noise: 0.4 px + 8 % misses 34.4 % -> 4.2 %, 0.8 px + 15 % 50.8 % -> 10.0 %.
Tilt error after 0.1 s: 9.8 deg -> 0.8 deg. Unreal detector error on the published slalom run: p50 0.15 px, p90 0.41,
p99 2.1.

## Other repo changes

- `render_airsim.py`: scratch under `tempfile.gettempdir()` instead of `/tmp`.
- `imu_reset_masked` now takes the IMU config (was default config after the first episode).
- README run steps 3 and 5 match the current `eval_student.py`.
- `eval_est.py` stores per-flight outcomes; `scripts/compare_runs.py` (paired McNemar), `scripts/pool_stage5.py`, `scripts/diag_belief*.py`, `stage6_unreal.py --est`.
- `tests/`: kinematic bench + 14 tests (`python -m pytest tests -q`, CPU, 49 s). `scripts/check_size_range.py`: the range study.
- `scripts/acro_est.py` stores per-flight outcomes, `compare_runs.py` reads them. `requirements-sim.txt` pins versions.
- Report builder: `fpv-improvements/report/` (`build.py --draft`, charts in `svg.py`, text in `sec_*.py`, data in `report/data/` made by `make_view.py`, `make_replay.py`, `tests/bench_series.py`, `tests/explore_estimator.py`).

## Closed loop on the server, Nov 23 (server back 09:00, GPU 0 only)

Stage 4 (detector noise model, published policy, 2,048 flights per track set, same flights for every estimator).
Three-lap rate in %, noise x1. Result folders on the server under `runs/exp/`, mirrored in `results/exp/`.

| track set | published | iter 1 | iter 2, entry | iter 2, entry + height | iter 3 = v6 |
|---|---|---|---|---|---|
| random | 92.48 | 98.83 | 98.93 | 98.88 | 99.32 |
| circuit | 98.19 | 99.41 | 99.41 | 99.27 | 99.46 |
| clockwise | 98.00 | 99.85 | 99.85 | 99.66 | 99.85 |
| figure8 | 80.08 | 96.68 | 99.41 | 99.37 | 99.41 |
| slalom | 79.25 | 97.02 | 96.97 | 96.83 | 98.58 |
| climb_dive | 85.30 | 95.46 | 95.46 | 95.41 | 95.56 |
| sprint_hairpin | 91.94 | 99.07 | 99.07 | 98.58 | 99.22 |

- Iteration 1 (`stage4_iter1/v6`): the nine bench fixes. Figure-8 kept 71 failures, all new against the published
  estimator: far anchors and the fit tie-break lock the half-turn twin at G1/G4 starts, crash inside 5 s.
- Iteration 2 (`stage4_iter2/`): entry-side prior (`entry_weight=0.4`) removes them (71 to 1 at perfect corners). The
  height gate tried for climb_dive changes nothing there and loses 11 flights on sprint_hairpin (paired, p=0.006):
  removed from the code.
- Iteration 3 (`stage4/v6`, final preset): standstill rule (`stall_steps=30`) moves the belief on when the drone
  hovers. Slalom x1 96.97 to 98.58, random 98.93 to 99.32, no track set worse.
- Final v6 against published at x1, flights gained/lost: random +145/-5, circuit +34/-8, clockwise +41/-3,
  figure8 +407/-11, slalom +416/-20, climb_dive +287/-77, sprint_hairpin +164/-15. Exact McNemar p < 1e-4 everywhere.
- Perfect corners, v6: random 99.76, circuit 99.76, clockwise 100.0, figure8 99.80, slalom 99.71, climb_dive 96.04,
  sprint_hairpin 99.66. Noise x2: 97.95, 99.07, 99.22, 97.95, 95.21, 93.99, 97.61.
- Climb and dive remainder (about 4.4 %): starts before G2/G5. Legs G2-G3, G3-G4, G5-G6, G6-G1 are congruent in plan,
  so two gates do not say which leg this is and the third gate is not in view until after the second pass. Not an
  estimator bug: the camera lacks the information. `--known-start` run queued to measure it.
- GPU 0 is shared since 10:02 with another user's job (`CellDetectionNew src.run_tier0`, 4.6 GB on each card, it also
  loads GPU 1). Stage 4 takes about 165-200 s per condition instead of 160. Stage 5 slices of 256 flights (22.6 GB)
  will not fit next to it.
- Known start (`--known-start`, x1, same flights): v6 climb_dive 95.56 to 99.66 (+85/-1), slalom 98.58 to 99.27,
  figure8 99.41 to 99.80; every set at 99.3 or better. Published estimator with known start: random 94.6, circuit 97.5,
  clockwise 96.9, figure8 90.2, slalom 88.3, climb_dive 95.2, sprint_hairpin 95.8. So v6's gain is not the start gate.
- Unreal slalom, flights 0:24 of the published run, 4 instances on GPU 0: published estimator 20 of 24 (same four
  flights fail as in the model page's per-flight file: 0, 15, 17, 23), v6 24 of 24, +4/-0, exact McNemar p = 0.125.
  Flights 0 and 15 hover for 30 s on the published estimator (speed under 0.7 m/s 97 % of the time, next gate shown
  right), flight 17 passes 5 gates and then flies around lost, flight 23 crashes at 2.4 s.
- v6 diag traces (x1, 2,048 flights each, `runs/exp/diag/*_x1_v6.npz`): climb_dive 101 fail, 88 of them first wrong
  after exactly 2 gates; slalom 33 fail; figure8 16 fail.
- Queue from 11:04: `s4abl` (ablation x1), then `chainA` (stage 5 random 0:1024 base and v6, latency bench, Unreal
  figure8 pair, `v6 reloc_evidence=5.0`), `uevideo` (side-by-side Unreal video of slalom flights 0 and 17).
- Round-3 preset at the other levels (results now in `*_iter3`): stage 5 random 0:1024 93.5 to 99.4 (+66/-5, p 1e-14,
  README 93.8 on 2,048); Unreal slalom 48 flights 41 to 48, figure8 24 flights 21 to 24 (pooled +10/-0, p 0.002);
  on-board latency 1.74 ms published, 1.72 ms v6 (batch 1, RTX 4090). Closed-loop ablation x1: every option costs
  flights when removed (range 93, tilt 72, anchors 72, rigid 67, entry 56, evidence 54, fit 50, stall 47, order 19,
  seen 15, direction 5 of 14,336); order, seen and direction not significant on any single track.
  `reloc_evidence=5.0` instead of 10: climb_dive +19/-6, figure8 +12/-3, slalom +14/-16, random +2/-6. Not adopted.

## Round 4, the split-S check (Nov 23, afternoon)

- Split-S (own policy `est_acro_v5/ckpt_eval1.pkl`, detector `C_acro`), Unreal 24 flights: published 23 of 24 with 1
  crash (same flight 13 fails as in the published file), round-3 preset 22 of 24 with 4 crashes. Three of the four are
  ground crashes in the dive 1.1 to 1.3 s after G1, next index right, next-gate pose wrong.
- Noise-model level (`scripts/acro_est.py`, 2,048 flights, per-flight outcomes added; `bin/acro_matrix.sh`):
  published 98.29 / 95.17 (perfect / x1) with 3 / 19 dive crashes, round-3 preset 97.75 / 97.66 with 34 / 30.
  Ablation on the split-S: without `order_weight` 99.12 / 98.68 with 4 / 7 dive crashes, without `fit_weight`
  99.22 / 98.83 with 4 / 5; every other option leaves 24 to 41 dive crashes.
- Tried and dropped: course-order priors only while unlocked (`order_first_lock`): split-S 97.85 / 97.27 with 32 / 34
  dive crashes, flat x1 -36 flights. The option is not in the code any more. So the harm of the prior is not a
  relock while locked. I do not know the mechanism.
- Unreal dive crashes are a second fault. Flights 16:24 (held 3 dive crashes): `tilt_fast=False` 2 crashes of 8,
  whole up vector off (`tilt_full_near=-1 tilt_full_far=-0.5`) 0 of 8. New option `tilt_full_frames` (whole up
  vector for the first N tilt measurements only).
- Candidates: T1 = round 3 + `tilt_full_frames=20`: split-S noise 97.71 / 97.61 (dive 34 / 27), flat x1 -12 flights
  (n.s.). T2 = T1 without `order_weight`: split-S noise 99.02 / 98.34 (dive 4 / 8), flat x1 -24 flights (n.s. per
  track), Unreal split-S 23 of 24 with 1 crash. T2 is the final `v6` preset (10 fixes).
- 15:18: round-3 results archived (`bin/archive_round3.sh`), job `final` reruns the v6 side with the final preset:
  stage 4 perfect/x1/x2, known start, stage 5 random 0:1024, Unreal slalom 0:24 and 24:48, figure8, video, diag,
  latency, ablation, cumulative. Split-S results of T2 are reused as `acro/v6` and `unreal/v6/split_s.json`.
- 17:06: `final` done. Final v6 against the published estimator, same flights:
  - Stage 4 x1: random 92.48 to 99.07 (+145/-9), circuit 98.19 to 99.51 (+34/-7), clockwise 98.00 to 99.85 (+40/-2),
    figure8 80.08 to 99.07 (+404/-15), slalom 79.25 to 98.34 (+411/-20), climb_dive 85.30 to 95.31 (+282/-77),
    sprint_hairpin 91.94 to 99.02 (+161/-16). Mean failure 10.68 % to 1.40 %. Largest p 2.5e-5 (circuit).
    The x1 file is flight-for-flight identical to the T2 test run.
  - Perfect corners: 99.7, 99.7, 100.0, 99.8, 99.7, 95.7, 99.7. Noise x2: 97.0, 99.5, 99.1, 96.6, 95.4, 93.7, 97.8.
  - Known start, v6 x1: climb_dive 95.3 to 99.6 (+93/-6), slalom 98.3 to 99.3, figure8 99.1 to 99.7.
  - Stage 5 random 0:1024: 93.5 to 99.4 (+65/-4, p 3e-15).
  - Unreal: slalom 48 flights 41 to 48, figure8 24 flights 21 to 24 (pooled +10/-0, p 0.002), split-S 23 to 23.
  - Split-S noise model: perfect 98.29 to 99.02 (dive crashes 3 and 4), x1 95.17 to 98.34 (+81/-16, dive 19 and 8).
  - Closed-loop ablation x1 (flights lost of 14,336 when one fix is removed): range 109, stall 74, fit 68, entry 65,
    anchors 64, rigid 63, tilt 58, evidence 47, seen 13, direction 8. Only direction is not significant on any track.
  - Cumulative x1 (mean failure): 10.68, range 6.45, tilt 6.14, fit 3.94, seen 3.90, anchors 3.38, entry 2.92,
    evidence 2.56, direction 2.56, rigid 1.91, stall 1.40.
  - Latency batch 1 on the 4090: published 1.74 ms, v6 1.72 ms (detector + estimator + policy).
- Replays regenerated from the new traces (figure8 flight 52, slalom flight 419), videos of slalom flights 0 and 17.
- Report built without `--draft`: `report/out/fpv-racing-report.html`.
- Evening: a second page from the same result files, `report/out/fpv-racing-comparison.html` (`report/compare.py`,
  built with `build.py --page compare`). It sets the published work next to this work: two dot grids of 1,000 flights,
  the baseline rerun, two videos and two replays, every test level in one chart, how the lost flights end, flights won
  and lost, the ten fixes as before and after, what v6 does not fix, the repository before and after, the timeline.
- While building it I found that four charts of the full report labelled an axis with a step of 2.5 as 0, 2, 5, 8, 10.
  Fixed in `svg.py` (`tick_digits`), full report rebuilt. Also: a replay now prints as its last frame, charts scroll
  sideways on a phone, and the note on tests reads "check scripts run by hand and no test suite".
- PDFs of both pages are made in headless Chrome with print media, A4, backgrounds on.

## One repository (Nov 23, 20:30)

- `fpv-improvements/` moved from beside the clone into it, so one repository holds the code changes and the study.
  The builder, the bench scripts and this log follow the new layout. Paths below are relative to the repository root.
- The work is committed on `main` on top of `1e63a62`. `origin` is the private repository
  `raghav-rathi/rl-fpv-racing`, `upstream` is `Abuudiii/rl-experiments`.
- The comparison page counts changed lines against the published commit, not against `HEAD`, so it builds the same
  after the commit. In the public repository that commit is the tag `published`.
- Not in the repository: `.venv-test`, the bench logs and the two clones of the model pages.
- `.venv-test` is a plain venv with `numpy`, `jax`, `flax`, `optax`, `scipy` and `pytest`. It was created at the old
  path, so call `fpv-improvements/.venv-test/bin/python` directly and do not source its `activate` script.

## Card 1 again, the open items prepared (Nov 30)

- 01:22:30 card 1 Xid 79 again, three and a half days after a server restart on Nov 26. `cuInit` returns 999 on both
  cards, so no GPU work until a reboot. The whole kernel log holds 18 of these faults on card 1 since Aug 20, three of
  them after Nov 22 while none of my jobs ran (Nov 24 01:41 and 23:52, Nov 30 01:22). In 15 of the 18 the driver marked
  card 0 as needing a reboot too. The reports said four earlier faults, read from a shorter log; both pages corrected.
- `scripts/train_est.py --est v6` trains on an option set of `estimator.PRESETS`. With the published arguments and
  `--est v6`, the estimator settings equal the published checkpoint's plus the v6 preset field by field, and the
  environment (apart from the batch) and PPO settings are the published ones, for the general and the split-S policy.
  Two iterations of 64 drones each ran on the server's CPU.
- `scripts/diag_belief.py --block layouts` flies the six layouts in one batch as `eval_est.py` does, `--flights` keeps
  some flights, `--acro` loads the split-S layouts (with `--seed 7100` the flights of `acro_est.py`). On the CPU the kept
  flights pass as many gates and fly as many steps as in `eval_est.py` and `acro_est.py`: 5 flights of the layouts
  batch, 2 random, 16 split-S.
- `scripts/diag_belief_plot.py --completed-by OTHER.npz` keeps the failures the other trace flew three laps on. Rows
  carry `slow_frac`, `batch_flight` and `layout`.
- Server scripts: `diag_lost.sh` (traces of the stage-4 x1 flights the two estimators end differently), `diag_acro.sh`
  (split-S traces with and without the course-order prior), `train_v6.sh rand|acro` (the published recipe on v6) and
  `remaining.sh` (everything left, in order, in one job). `stage4_matrix.sh`, `acro_matrix.sh` and `ue_one.sh` take the
  policy from `POLICY` and `ACRO_POLICY`, `unreal_pair.sh` the split-S batch from `ACRO_BATCH`.
- Preview from the per-layout traces of Nov 23, the same 2,048 flights for both estimators but not the evaluated ones,
  in `results/exp/diag/<layout>_x1_<est>_lost_{stats.json,sheet.png}` (`diag_belief_plot.py --completed-by`).
  Flights v6 loses against the published estimator and wins from it: climb dive 77 and 268, slalom 21 and 430,
  figure eight 13 and 425. On climb dive all 77 go wrong right after a true gate pass, 70 of them after two gates. The
  middle half end between 3.1 and 3.4 s, 43 on the ground and 33 out of bounds. v6 starts 75 of them with the wrong list index, the published
  estimator 38. v6's shown gate goes wrong at the second pass (median step 88). The "index right again at step 159"
  first written here counted steps after the flight had ended, where `wrong` is false; the traces of Dec 1 below
  measure it while the flight lasts. In plan view climb dive maps onto itself under a half turn (gate 0 onto 3, 1
  onto 4, 2 onto 5), only the heights differ. The faster relock in `remaining.sh` tests this directly.
- One climb-dive trace of 2,048 flights had not finished after 17 minutes on 16 CPU cores, against 31 s on the GPU.
  I stopped it when another project started CPU jobs at 03:24. The traces wait for the GPU.
- The full-report PDF of Nov 23 lacked the figure-8 and slalom failure sheets. They load lazily and that print never
  loaded them. Both PDFs reprinted through Chrome's DevTools `Page.printToPDF` (A4, backgrounds, margins 14 mm top and
  bottom and 12 mm at the sides as before, window 1280 px wide). The comparison PDF comes out as before, the full
  report now has the two sheets.
- After a reboot: `bin/job remaining -- $FPVW/bin/remaining.sh` (GPU 0 only).

## The open items run (Nov 30 to Dec 2)

- Nov 30 15:15, at the owner's request: load test on both cards (bf16 matmuls in JAX, `nvidia-smi` every second).
  Card 0 alone 163.6 TFLOPS at 450 W, 135.8 at 300 W (17% less). Both at 300 W: card 1 Xid 79 at 15:21:05, 67 s in,
  at 299-301 W and 64 °C, card 0 ran on at 300 W. That is the 19th Xid 79 on card 1 since Aug 20 and the 16th with
  card 0 marked as needing a reboot. No Xid 79 on card 0 in the whole log. Logs in `tmp/burn/` on the server.
- Nov 30 16:14 boot after the owner worked on the cards (the 450 W card, VBIOS 95.02.18.00.E0, is still at 42:00, the
  600 W card, 95.02.3C.80.26, at 41:00). Both cards at full load without a fault: 16:16 to 16:24 at 300 W each, 16:25
  to 16:36 with card 0 at a 600 W limit (500 W, peak 561 W, 167 TFLOPS) and card 1 at 450 W (430 W, 168.6 TFLOPS).
  Limits back to 450 W afterwards. Logs in `tmp/burn2/`, `tmp/burn4/` on the server.
- Dec 1 18:44 `bin/job remaining -- $FPVW/bin/remaining.sh` started on card 0.
- Faster relock, v6 with `reloc_evidence=5.0` (`runs/exp/stage4/v6_ev5`, `runs/exp/acro/v6_ev5`), against v6 on the
  same flights: climb dive 95.3 to 96.1 (+22/-6, p 0.004), sprint hairpin +10/-4, slalom +17/-13, figure eight
  +14/-13, seven track sets pooled +72/-45 (p 0.016); split-S exact corners +2/-0, detector noise +10/-2 (p 0.039).
  No track set worse by more than chance. Not put in the preset: every other run used v6 as it is, and Unreal has not
  flown it.
- Traces of the evaluated flights (`diag_lost.sh`): 154 random and 1,469 layout flights, the flights the two
  estimators end differently at x1. All pass as many gates as in `eval_x1.json` but one random flight on v6.
  `scripts/diag_pair.py` (new) counts how they start. v6 loses 146: it starts 113 with the wrong next gate (the
  published estimator 66 of the same flights, all completed), in 77 of them the gate after the one in front, and 77
  end before v6 has the index right (named tracks: median end 3.3 s). 77 of the 146 are climb dive, 76 of them wrong
  at the start (`climb_dive_x1_v6_lost_*`, `diag_belief_plot.py --layout`). The published estimator loses 1,477: it
  starts 1,214 wrong and 926 of those end before it has the index right. v6 starts 338 of them wrong and puts all
  right (named tracks: median 1.1 s).
- Split-S traces (`diag_acro.sh`), v6 with and without the course-order prior (`order_weight=0.15`), on the flights of
  `acro_est.py`. Exact corners: all 2,048 end as in the evaluation and last as long, 2,043 pass as many gates.
  Detector noise: 2,047 end the same way (three laps or not), 2,040 last as long, 1,900 pass as many gates (130 of the
  other 148 differ by 1 or 2 gates, late in flights of 36 to 40 gates). With exact corners the prior loses 31 flights against v6
  and wins 4. Of the 31, 30 start in front of G1 (the high gate, gates numbered from 1) with one gate in view; v6
  names it G1, the prior G6 (15), G4 (9) or G3 (6). The drone passes G1 at 1.0 s, 23 end before the belief is right,
  median end 2.8 s, 25 in a gate. With detector noise: 21 lost, 7 won, the same pattern. The 30 that start at G1 are
  the 30 with one gate in view (`one_gate_start_at` in `diag_pair.py`, added after the first pass of these files).
- Training `est_rand_v6` (`train_v6.sh rand`): 3.36e5 steps/s on card 0, 9,536 iterations, 7,464 s.
- Retrained general policy ("p6", `runs/percep/policy/train/est_rand_v6/ckpt_latest.pkl`, copied with its config and
  training log to `results/train/est_rand_v6/`) against the published policy, both on v6, the same flights
  (`runs/exp/stage4/p6`): mean failure over the seven track sets 0.82 to 0.52% exact corners, 1.40 to 0.99% detector
  noise, 3.01 to 2.37% twice the noise; pooled x1 +176/-118 (p 0.0009). Climb dive 95.3 to 99.3 (+90/-8; exact
  corners 95.7 to 99.95, 2,047 of 2,048, +88/-0), slalom 98.3 to 99.3 (+33/-14, p 0.008); sprint hairpin 99.0 to 97.6 (+15/-44,
  p 0.0002), figure eight exact corners 99.8 to 99.0 (+4/-20, p 0.0015), random 99.1 to 98.7 (+13/-21, p 0.23). Mean
  lap 1.3% longer (circuit 4.84 to 5.11 s). Synthetic renderer, random 0:1024 (`stage5/p6`, pooled by hand with
  `scripts/pool_stage5.py runs/exp/stage5/p6`, which `remaining.sh` does not run): 98.9 against 99.4 (+4/-9, p 0.27).
  Unreal: slalom 48 of 48, figure eight 24 of 24, as v6 with the published policy.
- Retrained split-S policy (`train_v6.sh acro`, 2,200 iterations, 1,871 s, `results/train/est_acro_v6/`): exact
  corners 99.0 to 99.5 (+15/-6, p 0.078), detector noise 98.3 to 98.8 (+28/-19, p 0.24), laps 4.61 to 4.39 s, crashes
  in the dive 8 to 3 (x1). Unreal 23 of 24, the same as v6 with the published split-S policy.
- 22:49 the Unreal runs of 240 flights per track started (`unreal_pair.sh ... _big`), about 32 s per flight with four
  instances, so about 11.5 h for the three tracks on both estimators, then the stage-5 slices, about 2.6 h. At 00:30
  the published estimator had flown 132 of its 192 new slalom flights, no Xid.
- Dec 2 00:30, a CPU trace (`JAX_PLATFORMS=cpu`, about 16 min each) of 512 climb-dive flights flown by the published
  and by the retrained policy, both on v6, while card 0 ran the queue. Moved to `runs/exp/diag_policy/` and compared by
  `server/diag_policy.sh` (`diag_pair.py`, now with `in_view` and `first_change_s`). Published 488, retrained 508 of
  512; the retrained policy wins 21 and loses 1. In those 21 both start with the wrong next gate. The published policy
  then sees 1.98 gates per frame in the first half second and 0.26 between 2.5 and 3 s, its first relock or jump comes
  at a median 3.04 s and 16 of the 21 end before the index is right. The retrained policy keeps 1.86 to 3.0 gates in
  view, relocks at 1.2 s and has the index right at a median 1.22 s. Over all 512 flights: 2.49 falling to 1.71 gates
  per frame against 2.56 to 2.47.
- Dec 2 about 00:45 the laptop changed networks and lost its route to the server (and github.com for a while). The
  queue does not depend on the laptop and ended at 13:21, exit 0, no Xid on either card since the boot of Nov 30 16:14.
- Unreal, 240 flights per track (`unreal/{base,v6}_big`, flights 48:240 slalom, 24:240 figure eight, 0:240 split-S
  from a batch of 256): slalom 86.5 to 97.9% (+26/-4, p 6e-5), figure eight 85.2 to 100.0% (+32/-0), split-S 93.8 to
  96.7% (+12/-5, p 0.14). With the earlier sets: slalom 207 to 236 of 240 (+33/-4), figure eight 205 to 240 of 240
  (+35/-0), both 412 to 476 of 480 (+68/-4, p 5e-16); split-S 248 to 255 of 264 (+13/-6, p 0.17).
- Synthetic renderer, all of it now (`pool_stage5.py runs/exp/stage5/{base,v6}` by hand after the last slice): random
  2,048 flights 92.8 to 98.7% (+133/-12); the README's 93.8% is inside the rerun's interval [91.6, 93.9]. Named
  tracks, the first 512 of each: published mean 92.7% (README 92.5% over 2,048), v6 98.8%, +219/-32; circuit 98.8 to
  99.8, clockwise 98.0 to 100.0, figure eight 83.4 to 99.2, slalom 89.3 to 98.2, climb dive 91.6 to 95.5 (+41/-21,
  p 0.015), sprint hairpin 94.9 to 99.8.

## The public repository (Dec 2)

- `raghav-rathi/autonomous-fpv-drone-racing` has its own history. One commit imports `fpv-racing/` and `.gitignore`
  as they are at `1e63a62` in `Abuudiii/rl-experiments` and carries the tag `published`. The nine commits of this work
  follow, with only `fpv-racing/`, `fpv-improvements/` and `.gitignore` kept. The server's address, login and work-folder
  path are replaced by `FPV_HOST` and `FPVW` in this log and in `server/`. The private `raghav-rathi/rl-fpv-racing`
  keeps the original history.
- Two more Unreal videos from the first 24 flights of `unreal/{base,v6}`, figure-8 flight 0 and split-S flight 13,
  about 1.5 min on GPU 0. The split-S needs the new `ue_pair_video.py --acro`, which registers the acrobatic layouts
  before the gates are rebuilt, as `stage6_unreal.py fly --acro` does, and films with the split-S chase camera. On the
  published estimator the figure-8 flight crashes into a gate after 2.16 s and the split-S flight leaves the arena
  after 3.7 s. v6 flies both for 30 s, 25 and 41 gates.
- Both pages show the four videos (`sec_c.video_figs`) and count changed lines against the tag `published`.
- `README.md`, `LICENSE` (MIT) and a GitHub Pages site: `docs/` plus the two pages and their PDFs, deployed by
  `.github/workflows/pages.yml`. `docs/media/` holds GIFs and web MP4s of the videos, charts of the comparison page in
  both themes and the social preview card.

## How the runs are made (GPU 0 only, one job at a time)

Set `FPV_HOST` to `user@host` of the GPU server and `FPVW` to the work folder on it. On the server `F=$FPVW`, and
`. $F/env.sh` sets `FPVW`, `PY` and the caches.

1. Sync: `rsync -a -e ssh --exclude __pycache__ --exclude .DS_Store --exclude runs --exclude third_party fpv-racing/ $FPV_HOST:$F/src/fpv-racing/`
   and `rsync -a -e ssh fpv-improvements/server/ $FPV_HOST:$F/bin/`, then `chmod +x $F/bin/*`.
2. Every GPU run goes through `bin/job NAME -- command` (GPU 0, lock, preflight, nice). `bin/jobwait NAME` blocks until it
   ends. `bin/chain.sh "step" "step" ...` runs several steps in order inside one job. Separate jobs race for the lock.
3. Stage 4: `bin/stage4_matrix.sh core|ablation|cumulative|known CONDITIONS` or `one CONDITIONS NAME est...`.
   Results `runs/exp/stage4/<name>/eval_<cond>.json`, compared with `scripts/compare_runs.py A.json B.json`.
4. Belief traces of failed flights: `bin/diag_v6.sh "x1"` writes `runs/exp/diag/<block>_x1_{base,v6}.npz`, stats and
   sheets. `bin/make_replay.py trace base.npz v6.npz --flight N --out runs/exp/replay/<name>.json` makes a report replay.
5. Stage 5: `bin/queue_stage5.sh OUT BLOCK:FROM:TO [--est v6]` in slices of 256, then `scripts/pool_stage5.py OUT`.
6. Unreal: `bin/unreal_pair.sh BLOCK [IDX] [TAG]` flies base and v6 on the same flights with 4 instances.
   `bin/ue_pair_video.py --a runs/exp/unreal/base --b runs/exp/unreal/v6 --block slalom --flights 0,17 --out runs/exp/video`
   renders a side-by-side video from the flight records. The split-S adds `--acro`, its policy and `--batch 32`.
7. Pull: `bash fpv-improvements/server/pull.sh` copies JSON, PNG, JPG and MP4 from `runs/exp` to `results/exp`.
8. Report: `fpv-improvements/.venv-test/bin/python fpv-improvements/report/build.py` (add `--draft` while inputs are
   missing), output `report/out/fpv-racing-report.html`. `--page compare` builds `report/out/fpv-racing-comparison.html`.
9. PDFs: `node fpv-improvements/report/pdf.mjs fpv-improvements/report/out/*.html` writes a PDF next to each page
   (headless Chrome, `Page.printToPDF`, A4, backgrounds, margins 14 mm top and bottom and 12 mm at the sides, a window
   1280 px wide). `CHROME` overrides the browser binary.

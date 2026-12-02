# FPV gate racing: PPO teacher, camera-only student

Goal: a network that races a quadrotor through gates from the FPV camera image alone, outputting the four stick
commands a human pilot sends (thrust and roll / pitch / yaw rate). Everything is simulation.

**Models and video:** https://huggingface.co/Abuudiii/fpv-gate-racing (camera student, below) and
https://huggingface.co/Abuudiii/fpv-perception-pipeline (perception pipeline, next section)

![The student flying from its camera, with a chase view](figures/third_person.gif)

Left: the student's own view in Unreal, the only thing it flies from. Bars: the sticks it commands; white tick: what
the teacher would have done. Right: a chase camera on the same flight (the drone model is drawn at twice its true
size; the student's view never contains it). Full videos with an overview camera are on the model page.

## Perception pipeline: no green gate

The camera students further down need the next gate painted green on tracks they have not seen. This version needs
nothing painted: a CNN finds the gates in the frame, written geometry turns them into a state estimate, and a PPO
policy flies on that estimate.

![Architecture overview and results](perception-pipeline/architecture.png)

| Slalom | Split-S (flies part of each lap upside down) |
|---|---|
| ![Slalom in Unreal](figures/slalom_pipeline.gif) | ![Split-S in Unreal](figures/split_s_pipeline.gif) |

Both clips are Unreal, flown by the pipeline, first flight from a fixed start. Full videos are on the
[model page](https://huggingface.co/Abuudiii/fpv-perception-pipeline).

Three laps completed in a 30-second flight, gates shifted and physics randomised per flight:

| Test | Flights | Three laps | Crashes | Lap time |
|---|---|---|---|---|
| Unreal, slalom | 24 | 20 of 24 (83%) | 1 | 6.71 s |
| Unreal, split-S | 24 | 23 of 24 (96%) | 1 | 4.67 s |
| Synthetic renderer, unseen random tracks | 2,048 | 93.8% | 4.6% | 6.14 s |
| Synthetic renderer, six named tracks | 2,048 each | 92.5% mean (85.2% to 98.7%) | 5.9% mean | |

On the same kind of unseen random tracks (256 flights) the 5-frame camera student completed three laps in 27.7% of
flights without the green gate and about 70% with it.

| Piece | File | What it does |
|---|---|---|
| Gate detector | `fpv/perception/detector.py`, `labels.py` | CNN, 3.9 M parameters. One 320×180 frame in, the corners of every visible gate out. Trained on frames labelled by the simulator; the teacher only flies the camera. |
| Geometry and state estimate | `fpv/perception/`, `fpv/env_est.py` | Written code. Corners to distance and direction, next gate from the course list, speed and tilt from the gates and a simulated noisy IMU. |
| Flight policy | `fpv/ppo_est.py`, `scripts/train_est.py` | The teacher's network retrained with PPO on noisy estimates (true corners plus a noise model of the detector; no frames rendered). |
| Closed loop | `scripts/eval_stage5.py`, `scripts/stage6_unreal.py` | Frame, detector, estimator, policy, sticks: on the synthetic renderer and in Unreal. |
| Split-S track | `fpv/acro.py`, `scripts/train_acro.py`, `scripts/train_est_acro.py` | A teacher rewarded for going inverted (on speed alone it banks to about 100° and does not flip), then the policy retrained on that track. |

- The detector trained on synthetic frames found the next gate in 74.2% of Unreal frames; after fine-tuning on 90,000
  labelled Unreal frames, 99.87%. The policy and estimator were not changed for Unreal.
- The pipeline is given the course before the flight (nominal gate positions and headings, in order), not the
  per-flight gate shifts or the drone's position.
- The Unreal numbers are 24 flights each in one Unreal scene. The split-S uses its own policy and detector fine-tune.
- Detector, estimator and policy take 2.2 ms per control step on an RTX PRO 4000.

Everything for this result is collected in [`perception-pipeline/`](perception-pipeline/README.md). Two experiments
that did not help are also in the code: a state-space memory layer in place of the frame stack (`fpv/student_ssm.py`)
and a memory layer on top of it (`fpv/student_mem.py`).

### Estimator v6

The flights the pipeline loses are lost in the written estimator, not in the networks. In recorded failures the policy
is shown its next gate in the wrong place before it crashes or stops. On the figure-8 with exact gate corners that holds
for 192 of 206 crashes. `--est v6` turns on ten fixes in the estimator that address this. They are listed in
`PRESETS["v6"]` in `fpv/perception/estimator.py`. All of them are off by default, and without the preset the estimator
behaves as published, bit for bit. The tables are the published policy and detector on the same flights, once with the
published estimator and once with v6. A policy retrained on v6 comes last.

The first table is the detector noise model, `scripts/eval_est.py --conditions x1`. It adds the noise model the policy
was trained with to the true corners and renders no frames. 2,048 flights per row, three laps completed:

| Track | Published estimator | v6 | Flights won / lost | v6, first gate announced |
|---|---|---|---|---|
| Unseen random tracks | 92.5% | 99.1% | 145 / 9 | 99.3% |
| Circuit | 98.2% | 99.5% | 34 / 7 | 99.8% |
| Clockwise | 98.0% | 99.9% | 40 / 2 | 99.7% |
| Figure-8 | 80.1% | 99.1% | 404 / 15 | 99.7% |
| Slalom | 79.2% | 98.3% | 411 / 20 | 99.3% |
| Climb and dive | 85.3% | 95.3% | 282 / 77 | 99.6% |
| Sprint into a hairpin | 91.9% | 99.0% | 161 / 16 | 99.4% |
| Split-S, its own policy | 95.2% | 98.3% | 81 / 16 | |

Every row differs with p < 0.001 in an exact McNemar test on the flights that changed, computed by
`scripts/compare_runs.py`. The last column is `--known-start`, which tells the pipeline which gate comes first. The
split-S row is `scripts/acro_est.py`.

Real detector, the same flights for both estimators:

| Test | Flights | Published estimator | v6 | Flights won / lost |
|---|---|---|---|---|
| Synthetic renderer, unseen random tracks | 2,048 | 92.8% | 98.7% | 133 / 12 |
| Synthetic renderer, six named tracks | 512 each | 92.7% mean | 98.8% mean | 219 / 32 |
| Unreal, slalom | 240 | 207 of 240 | 236 of 240 | 33 / 4 |
| Unreal, figure-8 | 240 | 205 of 240 | 240 of 240 | 35 / 0 |
| Unreal, split-S | 264 | 248 of 264 | 255 of 264 | 13 / 6 |

The synthetic-renderer rows are the 2,048 random-track flights behind the 93.8% at the top of this section and the
first 512 flights of each named track behind the 92.5% mean. Both published numbers fall inside the 95% intervals of
the reruns. The first 24 Unreal slalom flights and the first 24 split-S flights are the ones listed there, rerun on one
RTX 4090, and the same flights fail with the published estimator as in the published per-flight files. The other 240
split-S flights come from a batch of 256. On the 480 slalom and figure-8 flights together v6 wins 68 and loses 4,
p < 0.001. On the split-S the difference could be chance (p = 0.17). Detector, estimator and policy take 1.7 ms per
control step on an RTX 4090 with either estimator.

What the fixes change:

- **Range of far gates**, `size_range="angular"`. Far gates get their range from the angle between the rays through
  two corners. The longest pixel edge reads a gate near the image border up to 41% too near, because a pinhole camera
  stretches the border.
- **Tilt in the first frames**, `tilt_fast` and `tilt_full_frames`. The estimator starts level and the drone does not.
  For the first 20 tilt measurements a near gate gives the whole up vector, and those measurements are averaged in
  directly.
- **Tie-breaks at the first lock**, `fit_weight`, `next_seen_weight` and `entry_weight`. Several matchings of the
  gates in view to the course list explain the same detections. The estimator now prefers the one that fits closest,
  names a next gate the camera sees, and enters a near gate from the right side.
- **Far gates can anchor a matching**, `anchor_range`. Gates up to 8 m away qualify, where the limit was 3.55 m.
- **The belief is scored like its rivals**, `scur_rigid`, `reloc_evidence` and `pass_dir`. The estimator scores its
  belief against a rigid fit of the list instead of its own tracked gates, switches sooner on strong evidence, and
  remembers which way the drone went through a gate.
- **A standstill moves the belief on**, `stall_steps`. The policy hovers when it is shown a course it cannot fly.
  After 0.6 s of that, the estimator offers a matching it has not tried.

Two things did not survive the split-S. A prior on course order, `order_weight`, won 19 flights of 14,336 on the
six-gate tracks and cost 30 crashes in the dive of 2,048 split-S flights with exact corners, so it is not in the
preset. Traces of the same flights show why. 30 of the 31 flights it loses start in front of the high gate with only
that gate in view, and a single gate fits any place in the list. The prior named it as another gate, and the drone took
the dive on that belief. The other is the whole up vector of a near gate, which used to count for the whole flight. In
Unreal that crashed 3 of 24 split-S flights right after the high gate, so it is now limited to the first 20
measurements.

On the climb and dive 4.7% of the flights still fail. Four of its legs have the same shape in plan, so the first two
gates do not say which leg the drone is on, and the third gate comes into view only after the second is passed. No
estimator rule can replace the missing fact. The last column of the first table shows what announcing the start gate
does. Of the 146 flights v6 loses against the published estimator, 113 start with the wrong next gate. Halving the
evidence a relock needs, `--est v6 reloc_evidence=5.0`, wins 22 climb-and-dive flights back and loses 6 (p = 0.004),
and no other track set changes by more than chance. It is not in the preset, because every result here used the preset
as it is.

`scripts/train_est.py --est v6` trains a policy on the preset. The general policy retrained with the published
arguments plus `--est v6` (`../fpv-improvements/results/train/est_rand_v6/`) does better than the published policy on
v6 overall, though not on every track. Detector noise model, 2,048 flights per row, both on v6:

| Track | Published policy | Retrained policy | Flights won / lost |
|---|---|---|---|
| Unseen random tracks | 99.1% | 98.7% | 13 / 21 |
| Circuit | 99.5% | 99.9% | 10 / 3 |
| Clockwise | 99.9% | 99.7% | 3 / 6 |
| Figure-8 | 99.1% | 98.6% | 12 / 22 |
| Slalom | 98.3% | 99.3% | 33 / 14 |
| Climb and dive | 95.3% | 99.3% | 90 / 8 |
| Sprint into a hairpin | 99.0% | 97.6% | 15 / 44 |
| Split-S, its own policy | 98.3% | 98.8% | 28 / 19 |

Over the seven six-gate track sets the retrained policy wins 176 flights and loses 118 (p < 0.001). The climb and dive
comes close to what an announced start gate gives, and the sprint into a hairpin gets worse (p < 0.001). With the real
detector it completes 1,013 of 1,024 random tracks on the synthetic renderer, where the published policy on v6
completes 1,018, and in Unreal all 48 slalom and 24 figure-8 flights and 23 of 24 split-S flights, as the published
policies do on v6. The split-S row is its policy retrained the same way, up to iteration 2,200 like the published
checkpoint. Each is one training run. Traces of the climb and dive show where the gain comes from. After a wrong start
the published policy loses sight of the gates and v6 changes its mind at a median of 3.0 s, while the retrained policy
keeps them in view and v6 puts the start right at a median of 1.2 s.

```bash
P=runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl
E=runs/exp/stage4
python scripts/eval_est.py --policy $P --conditions perfect,x1 --out $E/base
python scripts/eval_est.py --policy $P --conditions perfect,x1 --out $E/v6 --est v6
python scripts/compare_runs.py $E/base/eval_x1.json $E/v6/eval_x1.json --label-a published --label-b v6
python scripts/eval_est.py --policy $P --conditions x1 --out $E/no_tilt --est v6 tilt_fast=False   # one option off
A=runs/percep/policy/train/est_acro_v5/ckpt_eval1.pkl                                             # the split-S
python scripts/acro_est.py --policy $A --conditions perfect,x1 --episodes 2048 --out runs/exp/acro/v6 --est v6
python scripts/train_est.py --variant rand --name est_rand_v6 --seed 407 --set ppo.total_steps=2.5e9 \
    est.place_mem_w=0.3 est.rescue_after_next=False --est v6                                    # the policy on v6
```

`scripts/eval_stage5.py` and `scripts/stage6_unreal.py` take the same `--est v6`. `scripts/diag_belief.py` records
what the estimator believed at every step of the failed flights, `scripts/diag_belief_plot.py` draws it, and
`scripts/diag_pair.py` compares two traces of the same flights.

The experiments behind these tables are in [`../fpv-improvements/`](../fpv-improvements/): the result file of every
run, the scripts that ran them on one RTX 4090, and two reports built from the result files.
`report/out/fpv-racing-comparison.pdf` there sets the published estimator next to v6, and
`report/out/fpv-racing-report.pdf` has the diagnosis and every fix.

## Result

Closed loop in Unreal, student alone, 20 s per episode. The teacher flies the same layouts, physics and spawns.

| Pilot | Input | Randomised: ≥ 3 laps (192 held-out episodes) | Crashes | Lap time | Nominal circuit: ≥ 3 laps (24 episodes) |
|---|---|---|---|---|---|
| Student | 3 camera frames + its previous action | 95.8% (184) | 4.2% (8) | 4.60 s | 100% |
| Teacher | exact state (43 numbers) | 100% | 0% | 4.59 s | 100% |

"Randomised" draws a new gate layout (±0.3 m, ±0.2 rad per gate), mass, thrust, drag and command delay per episode.
All 8 student crashes are gate-frame hits; 7 happen in the first 4 seconds, before the third gate. The evaluation ran
216 randomised episodes (96.3% with three laps); the first 24 repeat the seed of an earlier evaluation whose flights
went into the training data, so the table leaves them out.

![Top-down paths](figures/trajectory_student_vs_teacher.png)

## Other track shapes

The student above knows one circuit. A second teacher, trained with PPO on randomly generated six-gate tracks, flies
six named tracks. Five of them it never trained on; the sixth, the original circuit, is where the teacher it
started from was trained. This is the state-based teacher; the camera students for these tracks follow below.

| Track | ≥ 3 laps (2,048 randomised episodes) | Lap time | Crashes per flight-minute with stick noise (std 0.2) |
|---|---|---|---|
| Circuit (the original) | 100% | 4.73 s | 0.009 |
| Clockwise | 100% | 4.70 s | 0.008 |
| Figure-8 | 100% | 6.71 s | 0.059 |
| Slalom | 100% | 6.21 s | 0.025 |
| Climb and dive | 100% | 5.07 s | 0.024 |
| Sprint into a hairpin | 100% | 5.41 s | 0.036 |
| Random tracks (what it trained on) | 100% | 5.92 s | 0.039 |

![Teacher flights on the six tracks](figures/scenarios_teacher.png)

![Teacher on the figure-8, chase view](figures/figure8_teacher_chase.gif)

The track generator (`fpv.track.sample_tracks`) draws a new closed six-gate track for every episode: uneven loops in
both directions (straights into tight turns, weaves), two-lobe figure-eights, with height changes up to 1.8 m,
subject to spacing, turn-angle and clearance limits. The six named tracks (`fpv.track.SCENARIOS`) are not built into
it. How held-out they are differs: the figure-8 lies inside the generator's two-lobe family, so it is the weakest
test; the hairpin and the climb-and-dive are the furthest from the training mix. The slalom weaves through three of
its six gates, since a closed six-gate loop that keeps the next gate in view cannot weave all the way round.

What it took: starting from the single-circuit teacher (training from scratch on random tracks stalled at hovering), a
stronger reward for keeping the next gate in the camera's view, and then stronger stick noise in training, which
brought the crash rate under noise below 0.06 per flight-minute on every track.

## Camera student on the other tracks

A second camera student sees the last five frames, and **the next gate to fly through is drawn green** (the others
stay magenta): on a track it has not memorised, the image alone does not say which gate comes next. It was first
trained on randomly generated tracks only (831,000 Unreal frames), then **trained directly on two tracks, the
figure-8 and the climb-and-dive**, with DAgger in Unreal (about 447,000 frames flown on those two, four rounds,
mixed with the random-track frames at 30% of every batch).

| Track | Trained on it? | ≥ 3 laps, randomised episodes [95% interval] | Crashes | Lap time | Nominal track: ≥ 3 laps (24 episodes) |
|---|---|---|---|---|---|
| Figure-8 | yes | 100% of 96 [96, 100] | 0% | 6.74 s | 100% |
| Climb and dive | yes | 100% of 96 [96, 100] | 0% | 5.10 s | 100% |
| Circuit | no | 91.7% of 48 [80, 97] | 10.4% | 4.97 s | 100% |
| Slalom | no | 79.2% of 48 [66, 88] | 27.1% | 6.62 s | 87.5% |
| Clockwise | no | 72.9% of 48 [59, 83] | 33.3% | 5.10 s | 100% |
| Sprint into a hairpin | no | 35.4% of 48 [23, 50] | 72.9% | 6.44 s | 8.3% |

The two "yes" rows are the tuned checkpoint; the four "no" rows are the random-track checkpoint before that tuning,
shown as it flies, with no training on any of the four. The tuned checkpoint was not evaluated on them. One
evaluation pass per track in Unreal, 30 s episodes, randomised drone physics, gate positions and spawns; the teacher
completes three laps in every one of the same episodes. The tuned checkpoint was fixed on a separate selection seed
before the final pass. On the hairpin track 31 of 35 crashes are on the leg right after the hairpin.

![Three-lap rate by track](figures/post/three_lap_rate_by_track.png)

![Stick error against the teacher over the fine-tuning rounds](figures/post/dagger_rounds.png)

Stick error after each fine-tuning round is measured on 8 flights, so it is a trend; the published checkpoint is
round 4, the one checked on the selection seed.

![Tuned student on the figure-8](figures/figure8_student.gif)

![Tuned student on the climb-and-dive](figures/climb_dive_student.gif)

Checkpoints, evaluations and one video per track (first flight of a fixed seed, including the hairpin flight that
crashes) are on the model page under `tracks/student_two/` and `tracks/student_asis/`.

## How it works

PPO never sees a camera frame. A teacher learns to fly from exact state with PPO, and a CNN student then learns to
copy it from pixels by supervised learning.

```mermaid
flowchart LR
    subgraph S1[1. Teacher: PPO from state]
        CF[Crazyflow physics, 8,192 drones] --> T[Teacher policy]
    end
    subgraph S2[2. Student: imitation from pixels]
        FLY[Student flies in Crazyflow] --> R[Renderer draws its camera frame]
        R --> D[Frame + teacher's sticks for that state]
        D --> ST[Student CNN]
        ST --> FLY
    end
    T -->|labels every state| D
```

| Piece | File | What it does |
|---|---|---|
| Physics | `fpv/env.py` | Gate-racing environment on [Crazyflow](https://github.com/learnsyslab/crazyflow) (batched JAX quadrotor sim, Crazyflie-class `cf21B_500`), 500 Hz physics, 50 Hz policy. It is the only dynamics in every stage. |
| Teacher | `fpv/ppo.py` | PPO in JAX. Input: velocity, attitude, body rates, corners of the next two gates, previous action. MLP 3 × 256. |
| Closed loop | `fpv/closed_loop.py` | Steps Crazyflow for an outside pilot and returns the teacher's action for the current state (the label). |
| Tracks | `fpv/track.py` | Gate geometry, the six named tracks and the random-track generator. |
| Renderers | `fpv/render_airsim.py`, `fpv/render_synth.py` | Draw the FPV frame for a given pose. [Project AirSim](https://github.com/iamaisim/ProjectAirSim) (Unreal Engine 5, 24 instances on 6 GPUs) or a fast JAX ray caster. Neither does any physics. The Unreal renderer can also draw a drone model with chase and overview cameras for videos. |
| Student | `fpv/student.py` | CNN, 2.43 M parameters. Input: last three 320×180 frames + its previous action. |
| DAgger | `fpv/dagger.py` | The student flies, drifts into states the teacher never visits, the teacher labels them, the student is retrained. |

Design choices that mattered:

- **Rate commands.** The policy outputs thrust + body rates, the interface FPV pilots and Betaflight use. Crazyflow's
  `body_rate` mode also levels the drone; the environment zeroes those gains (`kR`, `ki_m`), and
  `checks/crazyflow_check.py` tests the step response.
- **A teacher that tolerates a bad pilot.** The first teacher scored 100% on its own but crashed 3.4 times per
  flight-minute under moderate stick noise. Training with off-course starts and action noise cut that to 0.04, which
  is what makes its labels useful once the student drifts.
- **Synthetic pre-training.** Closed loop, Unreal renders about 90 frames/s across six GPUs here; the ray caster
  renders about 2,500 at the same resolution on one. The student learned to fly on the ray caster first. With the same first 171,000 Unreal frames, the pre-trained network
  completed three laps in 24 of 24 test episodes and one trained from scratch in none.
- **Lock-step rendering.** `scripts/test_render_airsim.py` checks that every frame belongs to the pose that was sent
  (0 mismatches in 32,000 frames under load) and that gates appear where the camera model predicts. The third-person
  views are checked the same way (0 of 3,840 frames matched a step other than their own).

## Setup

One node with 6× H100 and 96 cores. Python 3.12.

```bash
python3.12 -m venv .venv-sim && .venv-sim/bin/pip install crazyflow "jax[cuda12]" matplotlib imageio-ffmpeg
bash scripts/setup_airsim.sh     # Project AirSim v1.0.1 Blocks build + client venv, under $FPV_AIRSIM_ROOT
```

`requirements-sim.txt` pins the package versions the "Estimator v6" numbers ran on
(`pip install -r requirements-sim.txt`). Those evaluations fit one 24 GB card: `scripts/eval_est.py` as it is,
`scripts/eval_stage5.py` in slices of 256 flights (`--idx a:b`, pooled with `scripts/pool_stage5.py`), Unreal with four
instances.

## Run

```bash
T=runs/teacher/cruise_wide_noise2_s1/ckpt_latest.pkl
F="ppo.total_steps=3e9 env.w_cam=0.1 env.w_crash=10 env.w_speed=0.05 env.speed_limit=4.0 env.p_wide=0.5"
UE='{"gpus":[0,1,2,3,4,5],"instances_per_gpu":4,"look":"stock"}'
R=runs/student/ue_a
py=.venv-sim/bin/python

# 1. teacher: off-course starts, then action noise on top (about 13 minutes each on one H100)
$py scripts/train_teacher.py --name cruise_wide_s1 --seed 1 --set $F
$py scripts/train_teacher.py --name cruise_wide_noise2_s1 --seed 21 --init runs/teacher/cruise_wide_s1/ckpt_latest.pkl \
    --set $F env.rand_action_noise=0.2 env.p_action_noise=0.5
$py scripts/eval_teacher.py $T

# 2. student on the synthetic renderer: once at the final resolution (weights), once at 160x90 (states to re-render)
D="--teacher $T --wide-spawn-p 0.3 --renderer synth --n-envs 256 --steps 600 --beta 1,0.5,0.3,0.15,0 --train-steps 6000,3000 --eval-episodes 256"
$py scripts/run_dagger.py --out runs/student/synth2_hr --rounds 10 $D --width 320 --height 180 --channels 32,64,96,128,192,192
$py scripts/run_dagger.py --out runs/student/synth3 --data-dir /tmp/fpv_student/synth3 --rounds 12 $D

# 3. the same states drawn by Unreal, then fine-tune the synthetic weights on them
$py scripts/rerender_dagger_shards.py --src /tmp/fpv_student/synth3 --out $R/data --renderer airsim \
    --renderer-args "$UE" --width 320 --height 180 --steps 600
$py scripts/train_student.py --data $R/data --init runs/student/synth2_hr/ckpt_r04.pkl --steps 8000 --out $R/pre_synth/ckpt.pkl
$py scripts/eval_student.py $R/pre_synth/ckpt.pkl --teacher $T --renderer airsim --renderer-args "$UE" --episodes 24 --nominal-episodes 0 \
    --steps 1000 --skip-teacher --sim-device cpu --seed 12345 --save-training-data $R/data --save-round 12

# 4. three correction rounds flown by the student in Unreal
$py scripts/run_dagger.py --out $R --renderer airsim --renderer-args "$UE" --sim-device cpu --init $R/pre_synth/ckpt.pkl \
    --first-round 13 --rounds 16 --steps 0 --beta 0 --train-steps 3000 --eval-episodes 48 --eval-steps 1000 --eval-as-data --resume

# 5. final evaluation and video (pilot's view + chase + overview)
$py scripts/eval_student.py $R/ckpt_latest.pkl --teacher $T --renderer airsim --renderer-args "$UE" --episodes 216 --nominal-episodes 24 \
    --steps 1000 --sim-device cpu --seed 12346 --held-out-from $R/data --out $R/best/eval.json
$py scripts/student_flight_video.py $R/ckpt_latest.pkl --teacher $T --renderer airsim --renderer-args "$UE" --sim-device cpu \
    --seed 2026 --scenario circuit --out $R/best/third_person

# 6. teacher for other track shapes: random tracks, starting from the circuit teacher
REC="env.w_crash=10 env.w_speed=0.05 env.speed_limit=4.0 env.p_wide=0.5 env.track=random env.w_cam=0.2"
$py scripts/train_teacher.py --name rt_D_cam02 --seed 105 --init $T \
    --set ppo.total_steps=3e9 $REC env.rand_action_noise=0.2 env.p_action_noise=0.5
$py scripts/train_teacher.py --name rt_G_D_noise3 --seed 108 --init runs/teacher/rt_D_cam02/ckpt_latest.pkl \
    --set ppo.total_steps=3e9 $REC env.rand_action_noise=0.3 env.p_action_noise=0.7
$py scripts/eval_teacher.py runs/teacher/rt_G_D_noise3/ckpt_latest.pkl --seed 7000 --records   # per-track metrics + flight records
$py scripts/flight_video.py runs/teacher/rt_G_D_noise3/records/*.npz --out runs/teacher/rt_G_D_noise3/videos --subdirs \
    --caption "{stem}: state-based teacher" --gpus 4 5 --ipg 4

# 7. camera student for other tracks (5 frames, next gate green): random tracks first, then the two tuned tracks
HL='{"gpus":[0],"instances_per_gpu":4,"look":"stock","highlight_target":true,"highlight_rgb":[0,1,0]}'
A=runs/student/ue_tracks/asis/ckpt.pkl          # round 21 of the random-track Unreal run
$py scripts/run_dagger.py --out runs/student/ue_tracks/two --train-scenarios figure8,climb_dive --init $A \
    --teacher runs/teacher/rt_G_D_noise3/ckpt_latest.pkl --renderer airsim --renderer-args "$HL" \
    --first-round 30 --rounds 60 --steps 1500 --beta 0 --train-steps 5000 --eval-episodes 8 --eval-steps 1500 \
    --eval-as-data --seed 500000 --wide-spawn-p 0.3 --extra-data <random-track data dirs> --extra-frac 0.3
$py scripts/extra_collect.py ...                # more collectors on the other GPUs, same checkpoint (see its docstring)
$py scripts/eval_student.py runs/student/ue_tracks/two/ckpt_r33.pkl --teacher runs/teacher/rt_G_D_noise3/ckpt_latest.pkl \
    --renderer airsim --renderer-args "$HL" --scenarios figure8 --episodes 96 --nominal-episodes 24 --seed 950001
```

Step 3 also evaluated a from-scratch network the same way, and both evaluations were stored as round 12 of the data
(`--save-training-data`: such a run prints its result and takes no `--out`). The published evaluation of step 5 ran
with the seed of step 3, 12345, which is why its first 24 episodes are left out of the result table. With another
seed and `--held-out-from $R/data`, as written above, `eval_student.py` refuses a seed that produced training data and
all 216 episodes are held out. `scripts/node_step.sh` and `scripts/sync_*.sh` run the above as Slurm job steps from a
laptop (`LOGIN`, `JOB`, `NODE_DIR`).

## Tests

`python -m pytest tests -q` runs 14 tests of the camera geometry, the estimator and the paired comparison. They need
`jax`, `numpy` and `pytest`, not the simulator, and take under a minute on a CPU. `tests/kinematic.py` is the bench
behind the estimator tests: a point drone follows a smooth path through a track, the camera model projects the gates,
and the estimator runs on those detections and a matching IMU signal.

## Limits

- The single-circuit student knows one circuit. The five-frame student was tuned on two tracks only, needs the next
  gate drawn green, and its untuned version is weak on the hairpin track.
- One Unreal scene (Blocks). Another look is untested.
- Cruise speed, about 4 m/s; this is not aggressive racing.
- Simulation only: no real flight-controller firmware, no real camera.
- Unreal instances sometimes failed to start when 24 were launched together. The renderer now retries failed
  instances one by one (no retry was needed in 120 later launches, and a forced failure is retried as designed).

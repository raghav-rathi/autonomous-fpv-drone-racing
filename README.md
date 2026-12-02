# Autonomous FPV drone racing with reinforcement learning and computer vision

<p align="center">
  <img src="docs/media/figure8_0.gif" width="770" alt="The same figure-8 flight in Unreal Engine 5 twice. On the left the published state estimator steers for the wrong gate and crashes after 2.2 seconds. On the right estimator v6 keeps racing.">
</p>
<p align="center"><sub>One figure-8 flight in Unreal Engine 5, flown twice by the same networks. Left, the published state estimator: the drone steers for the wrong gate and crashes after 2.2 s. Right, estimator v6: 25 gates in 30 s.</sub></p>

<p align="center">
  <a href="https://raghav-rathi.github.io/autonomous-fpv-drone-racing/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="https://raghav-rathi.github.io/autonomous-fpv-drone-racing/fpv-racing-comparison.html">Side-by-side comparison</a> &nbsp;·&nbsp;
  <a href="https://raghav-rathi.github.io/autonomous-fpv-drone-racing/fpv-racing-report.html">Full report</a> &nbsp;·&nbsp;
  <a href="#run-it">Run it</a>
</p>

A quadrotor races through six-gate tracks using only its forward camera and an IMU. A CNN finds the gates in each
frame. Written geometry and a state estimator turn the detections into a state, and a PPO policy turns that state into
the four stick commands a pilot sends, thrust and the roll, pitch and yaw rates, 50 times a second. It all runs in
simulation. [Crazyflow](https://github.com/learnsyslab/crazyflow) computes the physics in JAX and
[Project AirSim](https://github.com/iamaisim/ProjectAirSim) on Unreal Engine 5 renders the camera frames.

This repository adds estimator v6, ten fixes to the state estimator behind one flag, `--est v6`. The detector and the
policy stay the published networks, with no retraining. On the same 14,336 simulated flights, v6 cuts the flights that
miss three laps from 10.7% to 1.4%. It adds no run time. Detector, estimator and policy take 1.72 ms per frame with v6
and 1.74 ms with the published estimator on an RTX 4090, against a control step of 20 ms.

## Results

Every row flies the same flights twice, once on the published estimator and once on v6, so each flight is its own
control. The p-values are exact McNemar tests on the flights that changed.

| Test | Flights | Published estimator | v6 | Flights won / lost |
|---|--:|--:|--:|--:|
| Detector noise model, seven track sets, flights that miss three laps | 14,336 | 10.7% | 1.4% | 1,477 / 146 |
| Real detector on rendered frames, unseen random tracks, three laps | 2,048 | 92.8% | 98.7% | 133 / 12 |
| Real detector on rendered frames, six named tracks, three laps | 3,072 | 92.7% | 98.8% | 219 / 32 |
| Real detector in Unreal Engine 5, slalom and figure-8, three laps | 480 | 412 | 476 | 68 / 4 |
| Real detector in Unreal Engine 5, split-S with its own policy, three laps | 264 | 248 | 255 | 13 / 6 |

The hardest tracks gain the most. With the detector noise model the figure-8 goes from 80.1% to 99.1% of flights
finished and the slalom from 79.2% to 98.3%. In Unreal, v6 finishes all 240 figure-8 flights. The split-S result is
within chance, p = 0.17.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/chart_levels_dark.png">
    <img src="docs/media/chart_levels_light.png" width="788" alt="Three-lap rate of the published estimator and v6 with 95% intervals, for every track set at three test levels: the detector noise model, the real detector on rendered frames, and the real detector in Unreal Engine 5.">
  </picture>
</p>

## Videos

Each clip is one flight flown twice. The top row is the pilot's camera, the frame the detector gets. The bottom row is a
chase view with the true next gate in green.

| Split-S, flown by its own policy | Slalom |
|---|---|
| <img src="docs/media/split_s_13.gif" width="385" alt="Split-S flight in Unreal: the published estimator leaves the arena after 3.7 seconds, v6 flies through the inverted dives."> | <img src="docs/media/slalom_0.gif" width="385" alt="Slalom flight in Unreal: the published estimator hovers in front of the first gate, v6 races off."> |
| The published estimator flies away from its next gate and leaves the arena after 3.7 s. v6 passes 41 gates in 30 s, upside down through each dive. | The published estimator never sets off and hovers in front of the first gate for 30 s. v6 passes 26 gates. |

All four videos are on the [project page](https://raghav-rathi.github.io/autonomous-fpv-drone-racing/#videos).

## How it works

```mermaid
flowchart LR
    cam["FPV camera, 320 x 180, 50 Hz"] --> det["Gate detector, CNN"]
    det --> geo["Geometry, corners to range and heading"]
    geo --> est["State estimator v6"]
    imu["IMU"] --> est
    est --> pol["PPO policy"]
    pol --> cmd["Thrust and three body rates"]
    classDef changed stroke:#e45cc0,stroke-width:3px
    class geo,est changed
```

The flights the published pipeline loses are lost in the written estimator, not in the networks. The estimator has to
decide which gate of the course the camera is looking at. When it gets that wrong, the policy flies a clean line to
the wrong gate. On the figure-8 with exact gate corners, the policy was shown its next gate in the wrong place before
192 of 206 crashes. v6 changes how the estimator measures gates and how it decides:

| Fix | Published estimator | v6 |
|---|---|---|
| Range from angles | The range of a far gate came from its longest edge in pixels. That reads a gate near the image border too near. | The range comes from the angle between the rays through two corners. |
| Tilt in the first frames | The estimator started level and corrected its tilt with a gain of 0.05 per frame. | The first 20 tilt measurements take the whole up vector of a near gate and are averaged in directly. |
| Fit tie-break | Among matchings that explained the same detections, the first in the list won. | The matching that fits the detections closest wins. |
| Seen-next prior | The gate shown as next could be one that is only predicted from the course list. | A matching whose next gate the camera sees is preferred. |
| Far anchors | Only a gate nearer than 3.55 m could start a matching. | Gates up to 8 m away can, and the mirrored heading is tried as well. |
| Entry-side prior | A near gate could be matched turned round, which is how the figure-8 was taken for its half-turn twin. | A near gate seen from its exit side costs the matching 0.4. |
| Evidence relock | A better matching had to win ten frames in a row before the belief changed. | Strong evidence changes the belief sooner. |
| Pass direction | A gate's direction of travel stayed unknown after the drone had flown through it. | The direction is remembered, and a matching that reverses it is penalised. |
| Rigid scoring | The belief was scored on its own tracked gates, which follow the detections whatever their labels. | The belief is scored on a rigid fit of the course list, as its rivals are. |
| Standstill rule | When the drone held still nothing changed the belief, and the flight ran out its 30 seconds. | After 0.6 s at a standstill the estimator offers a matching it has not tried. |

Every fix is off by default. Without `--est v6` the estimator behaves as published, bit for bit, and
`fpv-improvements/tests/identity_check.py` checks that on 72 flights.

## Limits

- Simulation only. No real drone has flown this code.
- The split-S is the only acrobatic track, and its gain in Unreal is within chance.
- A policy retrained on v6 with the published recipe wins 176 flights and loses 118 against the published policy on v6,
  p < 0.001, but does worse on the sprint into a hairpin. It is one training run, so the tables above use the
  published policy.
- v6 loses 146 flights the published estimator finished, 77 of them on the climb and dive. Seen from above, that
  track maps onto itself under a half turn and only the gate heights differ, so at the start its two halves are easy
  to confuse.

## Run it

Setup, the published checkpoints and the training commands are in [`fpv-racing/README.md`](fpv-racing/README.md).
The numbers above ran on one RTX 4090 with the versions in `fpv-racing/requirements-sim.txt`. To fly a published
checkpoint on both estimators and compare them flight by flight:

```bash
cd fpv-racing
P=runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl
python scripts/eval_est.py --policy $P --conditions x1 --out runs/exp/stage4/base
python scripts/eval_est.py --policy $P --conditions x1 --out runs/exp/stage4/v6 --est v6
python scripts/compare_runs.py runs/exp/stage4/base/eval_x1.json runs/exp/stage4/v6/eval_x1.json
```

The estimator tests need no simulator and run in under a minute:

```bash
cd fpv-racing && python -m pytest tests -q
```

## Reports

Two pages hold the full story, built from the result files in `fpv-improvements/results/`:

- [Side-by-side comparison](https://raghav-rathi.github.io/autonomous-fpv-drone-racing/fpv-racing-comparison.html)
  ([PDF](https://raghav-rathi.github.io/autonomous-fpv-drone-racing/fpv-racing-comparison.pdf)): the published
  pipeline and v6 on the same flights, with videos and replays you can scrub.
- [Full report](https://raghav-rathi.github.io/autonomous-fpv-drone-racing/fpv-racing-report.html)
  ([PDF](https://raghav-rathi.github.io/autonomous-fpv-drone-racing/fpv-racing-report.pdf)): the reproduction of the
  published numbers, the diagnosis with failure sheets, every fix and every result table.

`python fpv-improvements/report/build.py` rebuilds the full report and `--page compare` the comparison.
`node fpv-improvements/report/pdf.mjs fpv-improvements/report/out/*.html` prints both to PDF.

## Repository layout

| Path | What it holds |
|---|---|
| `fpv-racing/` | The simulator setup, training, the perception pipeline and estimator v6 in `fpv/perception/estimator.py` |
| `fpv-racing/tests/` | The estimator tests and a kinematic bench |
| `fpv-improvements/results/` | The result file of every run behind the tables |
| `fpv-improvements/report/` | The report builder and the two pages with their PDFs in `out/` |
| `fpv-improvements/server/` | The scripts that ran the experiments on one GPU |
| `fpv-improvements/WORKLOG.md` | The run record with every intermediate result |
| `docs/` | The project page |

The tag `published` marks the pipeline before v6. `git diff published -- fpv-racing` shows every code change.

## License

MIT, see [LICENSE](LICENSE).

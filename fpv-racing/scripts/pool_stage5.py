"""Pool the slices of a stage-5 run (`scripts/eval_stage5.py run --idx a:b --rec-dir ...`) into one result per block.

    .venv-sim/bin/python scripts/pool_stage5.py runs/percep/stage5/eval/main [--rec-dir <dir>] [--out pooled.json]

The closed loop with rendered frames needs about 17 GB + 22 MB per flight of GPU memory, so on a 24 GB card a block
of 2,048 flights is flown as eight calls of 256. This script reads the per-step records of every slice
(``<rec-dir>/<run>_<block>_<name>.npz``, default ``<run dir>/rec``) and writes, per block, the pooled metrics with
the definitions of `scripts/eval_teacher.py` (three laps = 18 gates, crash = ended by gate / ground / bounds, lap
time = mean of the non-overlapping 6-gate intervals from the first pass) and one row per flight
(``flights``: slice start + index, gates, outcome, seconds, share of steps with a wrong next-gate index / pose), so
that two runs over the same flights can be compared flight by flight (`scripts/compare_runs.py`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

OUTCOME = ("time_limit", "gate_crash", "ground", "out_of_bounds")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def flights_of(rec: dict, offset: int, dt: float = 0.02) -> list[dict]:
    alive, passed, ended, outcome = rec["alive"], rec["passed"], rec["ended"], rec["outcome"]
    out = []
    for e in range(alive.shape[1]):
        steps = int(alive[:, e].sum())
        end = int(ended[:, e].argmax()) if ended[:, e].any() else alive.shape[0] - 1
        ps = np.flatnonzero(passed[:, e])
        laps = (ps[6::6] - ps[:-6:6]) * dt if len(ps) > 6 else np.zeros(0)
        out.append(dict(
            flight=offset + e, gates=int(len(ps)), outcome=int(outcome[end, e]) if ended[:, e].any() else 0,
            seconds=round(steps * dt, 2), lap_s=[round(float(x), 2) for x in laps],
            wrong_frac=float(rec["wrong"][:steps, e].mean()) if steps else 0.0,
            pose_wrong_frac=float(rec["pose_wrong"][:steps, e].mean()) if steps else 0.0,
            pose_wrong_before_end=bool(rec["pose_wrong"][max(steps - 26, 0) : steps, e].any()),
        ))  # fmt: skip
    return out


def pooled(flights: list[dict]) -> dict:
    n = len(flights)
    g = np.array([f["gates"] for f in flights])
    oc = np.array([f["outcome"] for f in flights])
    laps = np.concatenate([np.asarray(f["lap_s"], float) for f in flights]) if n else np.zeros(0)
    k3, kc = int((g >= 18).sum()), int((oc > 0).sum())
    crashes = [f for f in flights if f["outcome"] > 0]
    return dict(
        flights=n, three_laps=k3, frac_3_laps=k3 / n, frac_3_laps_ci95=wilson(k3, n), frac_1_lap=float((g >= 6).mean()),
        crashes=kc, crash_rate=kc / n, crash_rate_ci95=wilson(kc, n),
        crash_by_cause={OUTCOME[c]: int((oc == c).sum()) for c in (1, 2, 3)},
        no_crash_under_3_laps=int(((oc == 0) & (g < 18)).sum()),
        crashes_after_wrong_pose=int(sum(f["pose_wrong_before_end"] for f in crashes)),
        gates_mean=float(g.mean()), lap_time_s=float(laps.mean()) if len(laps) else None, n_laps=int(len(laps)),
        flight_minutes=float(sum(f["seconds"] for f in flights) / 60),
        wrong_step_frac=float(np.average([f["wrong_frac"] for f in flights], weights=[max(f["seconds"], 1e-9) for f in flights])),
        pose_wrong_step_frac=float(np.average([f["pose_wrong_frac"] for f in flights],
                                              weights=[max(f["seconds"], 1e-9) for f in flights])),
    )  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="output directory of the eval_stage5.py calls")
    ap.add_argument("--rec-dir", default=None)
    ap.add_argument("--out", default=None, help="default <run>/pooled.json")
    args = ap.parse_args()
    run = Path(args.run)
    rec_dir = Path(args.rec_dir) if args.rec_dir else run / "rec"
    blocks: dict[str, list] = {}
    for p in sorted(rec_dir.glob(f"{run.name}_*.npz")):
        if p.name.startswith("video_"):
            continue
        meta = run / (p.name[len(run.name) + 1 : -4] + ".json")
        if not meta.exists():
            continue  # a slice that did not finish
        info = json.loads(meta.read_text())
        idx = info["idx"]
        rec = np.load(p)
        blocks.setdefault(info["block"], []).append((idx[0], flights_of(rec, idx[0]), info))
    res = {}
    for block, parts in blocks.items():
        parts.sort(key=lambda x: x[0])
        flights = [f for _, fl, _ in parts for f in fl]
        seen = [f["flight"] for f in flights]
        assert len(seen) == len(set(seen)), f"{block}: overlapping slices"
        first = parts[0][2]
        res[block] = pooled(flights) | dict(
            slices=[[p[0], p[0] + len(p[1])] for p in parts], seed=first["seed"], batch=first["batch"],
            policy=first["policy"], detector=first["detector"], thr=first["thr"], est=first["est"],
            known_start=first["known_start"], flights_list=flights)  # fmt: skip
        m = res[block]
        lo, hi = m["frac_3_laps_ci95"]
        print(f"{block:>15}: {m['flights']:5d} flights  3 laps {100 * m['frac_3_laps']:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]  "
              f"crash {100 * m['crash_rate']:5.1f}%  no-crash failures {m['no_crash_under_3_laps']:4d}  lap {m['lap_time_s']}  "
              f"pose-wrong {100 * m['pose_wrong_step_frac']:.2f}%")  # fmt: skip
    out = Path(args.out) if args.out else run / "pooled.json"
    out.write_text(json.dumps(res))
    print("wrote", out)


if __name__ == "__main__":
    main()

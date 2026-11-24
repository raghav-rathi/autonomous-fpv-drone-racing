"""Data for the report's flight replays: one episode flown twice, with what each estimator showed the pilot.

    # closed-loop belief traces of the same episode under two estimators (scripts/diag_belief.py, same block and seed)
    make_replay.py trace A.npz B.npz --flight 37 --names "published estimator" "v6 estimator" --title "..." --out replay_x.json
    # kinematic bench (tests/kinematic.py): the drone flies the right path whatever it is shown
    cd fpv-racing && make_replay.py bench --layout figure8 --start 1 --out replay_bench.json

Output: report/data/<out>: gates of the episode, and per panel the path, the gate shown as next and after next, and
whether the next gate was shown in the wrong place, at 25 Hz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUTCOME = ("flew the full 30 s", "hit a gate", "hit the ground", "left the arena")
EVERY = 2  # 50 Hz records -> 25 Hz


def r2(a):
    return np.round(np.asarray(a, np.float64), 2).tolist()


def panel(name, pos, yaw, target, est_nxt, shown, shown_after, pose_wrong, steps, outcome, gates, crashed=False):
    s = slice(0, steps, EVERY)
    return dict(name=name, x=r2(pos[s, 0]), y=r2(pos[s, 1]), z=r2(pos[s, 2]), yaw=r2(yaw[s]), bx=r2(shown[s, 0]), by=r2(shown[s, 1]),
                ax=r2(shown_after[s, 0]), ay=r2(shown_after[s, 1]), wrong=np.asarray(pose_wrong[s], int).tolist(),
                idx=np.asarray(est_nxt[s], int).tolist(), tgt=np.asarray(target[s], int).tolist(), outcome=outcome, gates=int(gates),
                seconds=round(steps * 0.02, 2), crashed=bool(crashed))  # fmt: skip


def from_trace(path, flight):
    z = np.load(path, allow_pickle=True)
    alive = z["alive"][:, flight]
    steps = int(alive.sum())
    ended = z["ended"][:, flight]
    oc = int(z["outcome"][ended.argmax(), flight]) if ended.any() else 0
    nxt = z["est_nxt"][:, flight].astype(int)
    gw = z["gates_w"][:, flight].astype(np.float32)  # (T, 6, 3) estimated gate centres in the world
    t = np.arange(len(nxt))
    return dict(pos=z["pos"][:, flight].astype(np.float32), yaw=z["yaw"][:, flight].astype(np.float32), target=z["target"][:, flight],
                est_nxt=nxt, shown=gw[t, nxt], shown_after=gw[t, (nxt + 1) % 6], pose_wrong=z["pose_wrong"][:, flight], steps=steps,
                outcome=OUTCOME[oc], gates=int(z["passed"][:, flight].sum()), crashed=oc > 0), z["gates_pos"][flight], z["gates_yaw"][flight]  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["trace", "bench"])
    ap.add_argument("traces", nargs="*")
    ap.add_argument("--flight", type=int, default=0)
    ap.add_argument("--names", nargs=2, default=["published estimator", "v6 estimator"])
    ap.add_argument("--title", default="")
    ap.add_argument("--layout", default="figure8")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=None, help="trace mode: show a flight that does not crash for this long")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "trace":
        (pa, gp, gy), (pb, gp_b, _) = from_trace(a.traces[0], a.flight), from_trace(a.traces[1], a.flight)
        assert np.allclose(gp, gp_b, atol=1e-3), "the two traces are not the same episode"
        if a.max_seconds:  # a crash is always shown in full
            for p in (pa, pb):
                if not p["crashed"]:
                    p["steps"] = min(p["steps"], int(a.max_seconds / 0.02))
        panels = [panel(a.names[0], **pa), panel(a.names[1], **pb)]
    else:
        import dataclasses
        import sys

        sys.path.insert(0, "tests")
        import kinematic as K
        from fpv.perception.estimator import PRESETS, EstConfig

        v5 = EstConfig(place_mem_w=0.3, rescue_after_next=False)
        fl = [f for f in K.layout_flights(a.layout) if f["start"] == a.start]
        gp, gy = fl[0]["gates_pos"], fl[0]["gates_yaw"]
        panels = []
        for name, cfg in zip(a.names, (v5, dataclasses.replace(v5, **PRESETS["v6"]))):
            r = K.fly(cfg, fl, pitch=float(np.radians(10.0)))
            T = len(fl[0]["pos"])
            panels.append(panel(name, fl[0]["pos"], fl[0]["yaw"], r["target"][:, 0], r["est_nxt"][:, 0], r["shown"][:, 0],
                                r["shown_after"][:, 0], r["pose_wrong"][:, 0], T, "kinematic flight on the right path",
                                len(np.flatnonzero(np.diff(r["target"][:, 0]) != 0)), ))  # fmt: skip
    out = dict(title=a.title, dt=0.02 * EVERY, gates=dict(pos=r2(gp), yaw=r2(gy)), panels=panels)
    # a bare file name goes next to the report's other data, a path is taken as it is (e.g. on the server)
    dst = Path(a.out) if "/" in a.out else Path(__file__).resolve().parent / "data" / a.out
    dst.write_text(json.dumps(out))
    print("wrote", dst, {p["name"]: (p["outcome"], p["gates"], p["seconds"], f"{100 * np.mean(p['wrong']):.1f}% wrong") for p in panels})


if __name__ == "__main__":
    main()

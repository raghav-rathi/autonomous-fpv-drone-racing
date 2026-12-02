"""Side-by-side Unreal video of one randomised flight flown by the pipeline under two estimators.

    python ue_pair_video.py --a runs/exp/unreal/base --b runs/exp/unreal/v6 --block slalom --flights 0,17 \
        --seconds 14 --out runs/exp/video

Takes the flight records of `scripts/stage6_unreal.py fly` (rec/<block>_*.npz), rebuilds the gates of those flights
from the stage-4 batch as `fly` does, renders the pilot's view and a chase view of both flights in Unreal and writes
<out>/<block>_<flight>.mp4 (left run A, right run B, 25 frames per second), a poster frame and a small JSON.
Run from the project root, on the GPU the renderer may use.

The split-S flies its own policy from a batch of 32 with the acrobatic layouts registered, as `unreal_pair.sh` runs it:

    python ue_pair_video.py --a runs/exp/unreal/base --b runs/exp/unreal/v6 --block split_s --flights 13 --acro \
        --policy runs/percep/policy/train/est_acro_v5/ckpt_eval1.pkl --batch 32 --out runs/exp/video

With --acro the chase view is `stage6_unreal.acro_chase_camera` (world-frame camera that stays on the drone through
the inverted dive) instead of `render_airsim.chase_camera`, which follows the body heading and turns around in it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [".", "scripts"]  # run from the project root
EVERY = 2  # 50 Hz records -> 25 frames per second
FPS = 50 // EVERY


def find(run, block, flight):
    """(record file contents, column) of a flight in a `fly` output folder."""
    for f in sorted((Path(run) / "rec").glob(f"{block}_[0-9]*.npz")):
        z = np.load(f)
        hit = np.flatnonzero(z["idx"] == flight)
        if len(hit):
            return z, int(hit[0])
    raise SystemExit(f"flight {flight} of {block} is not in {run}/rec")


def flight_gates(policy, block, flights, seed, batch, thr):
    """Gate positions and headings of flights of the stage-4 batch, drawn as `stage6_unreal.py fly` draws them."""
    import jax
    from eval_stage5 import policy_and_est

    from fpv import track
    from fpv.env_est import EstEnv, condition

    _, env_cfg, est_cfg = policy_and_est(argparse.Namespace(policy=policy, est=[]))
    ecfg = dataclasses.replace(condition("x1"), known_start=False, est=dataclasses.replace(est_cfg, conf_min=thr))
    names = list(track.SCENARIOS)
    if block == "random":
        n_full, key, circ, off = batch, jax.random.key(seed), None, 0
    else:
        layouts = [track.circuit_arrays(track.resolve(nm)) for nm in names]
        circ = (np.repeat(np.stack([p for p, _ in layouts]), batch, 0), np.repeat(np.stack([y for _, y in layouts]), batch, 0))
        n_full, key, off = len(names) * batch, jax.random.key(seed + 20), names.index(block) * batch
    race = jax.jit(EstEnv(dataclasses.replace(env_cfg, n_envs=n_full), ecfg, circuit=circ).reset)(key)[0].race
    idx = np.asarray(flights) + off
    return np.asarray(race.gates_pos)[idx], np.asarray(race.gates_yaw)[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="fly output folder of the left run")
    ap.add_argument("--b", required=True, help="fly output folder of the right run")
    ap.add_argument("--names", nargs=2, default=["published estimator", "v6 estimator"])
    ap.add_argument("--block", default="slalom")
    ap.add_argument("--flights", default="0")
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--policy", default="runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl")
    ap.add_argument("--acro", action="store_true", help="acrobatic layouts (split_s): register fpv.acro, acro chase camera")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--panel", default="384x216")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--crf", type=int, default=29)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.acro:
        from fpv import acro

        acro.register()  # before flight_gates lists track.SCENARIOS, as `stage6_unreal.py fly --acro` does
    import flight_video
    import imageio.v2 as imageio
    from PIL import Image

    from fpv import render_airsim as ra

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    flights = [int(x) for x in a.flights.split(",")]
    size = tuple(int(x) for x in a.panel.split("x"))
    n_steps = int(a.seconds * 50)
    gp, gy = flight_gates(a.policy, a.block, flights, a.seed, a.batch, a.thr)
    records, meta = [], []
    for fi, flight in enumerate(flights):
        for run, name in zip((a.a, a.b), a.names):
            z, j = find(run, a.block, flight)
            alive = int(z["alive"][:, j].sum())
            T = min(alive, n_steps)
            starts = np.arange(0, T, EVERY)
            s = slice(0, T, EVERY)
            passed = np.add.reduceat(z["passed"][:T, j].astype(int), starts) > 0
            # the gates are right if replaying the gate logic on the recorded path finds the recorded passes
            replay, _ = flight_video.gate_passes(z["pos"][:alive, j].astype(np.float64), gp[fi].astype(np.float64), gy[fi].astype(np.float64))
            assert abs(int(replay.sum()) - int(z["passed"][:alive, j].sum())) <= 1, (flight, name, int(replay.sum()), int(z["passed"][:alive, j].sum()))
            p = flight_video.save_record(out / "rec" / f"{a.block}_{flight}_{len(records) % 2}.npz", pos=z["pos"][s, j], quat=z["quat"][s, j],
                                         action=z["action"][s, j], gates_pos=gp[fi], gates_yaw=gy[fi], passed=passed,
                                         target=z["target"][s, j], name=name, hz=FPS)  # fmt: skip
            records.append(flight_video.load_record(p))
            oc = int((z["outcome"][:, j] * z["ended"][:, j]).sum())
            meta.append(dict(flight=flight, name=name, crashed=oc > 0, flight_seconds=alive / 50, gates_30s=int(z["passed"][:, j].sum()),
                             speed=np.linalg.norm(z["vel"][s, j], axis=-1), frames=len(starts)))  # fmt: skip
    if a.acro:
        import stage6_unreal

        cams = [(rec["pos"], stage6_unreal.acro_chase_camera(rec, *size, ra.TP_HFOV_DEG)) for rec in records]
        ra.chase_camera = lambda pos, *args, **kw: next((*c, {"camera": "acro_chase_camera"}) for p, c in cams if p is pos)
    frames, _ = flight_video.render_records(records, ["fpv", "chase"], size, [a.gpu], 2, "stock", ra.DRONE_SCALE, highlight=("chase",))
    W, H = size
    for fi, flight in enumerate(flights):
        pair = [2 * fi, 2 * fi + 1]
        n = max(meta[k]["frames"] for k in pair)
        dst = out / f"{a.block}_{flight}.mp4"
        w = imageio.get_writer(dst, fps=FPS, codec="libx264", quality=None, macro_block_size=1, pixelformat="yuv420p",
                               ffmpeg_params=["-crf", str(a.crf), "-preset", "slow", "-movflags", "+faststart"])  # fmt: skip
        poster = None
        for t in range(n):
            canvas = np.zeros((2 * H + 2, 2 * W + 2, 3), np.uint8)
            for c, k in enumerate(pair):
                m, rec = meta[k], records[k]
                tt = min(t, m["frames"] - 1)
                over = m["crashed"] and t >= m["frames"] - 1
                state = f"crashed at {m['flight_seconds']:.1f} s" if over else f"{m['speed'][tt]:.1f} m/s"
                top = flight_video.annotate(frames[k]["fpv"][tt], m["name"], f"gates {int(rec['gates_cum'][tt])}   {state}", font_size=13)
                bot = flight_video.annotate(frames[k]["chase"][tt], "chase view, next gate green", f"t {t / FPS:4.1f} s", font_size=13)
                x = c * (W + 2)
                canvas[:H, x : x + W] = top
                canvas[H + 2 :, x : x + W] = bot
            w.append_data(canvas)
            if t == int(0.6 * n):
                poster = canvas
        w.close()
        Image.fromarray(poster).save(out / f"{a.block}_{flight}.jpg", quality=82)
        info = dict(block=a.block, flight=flight, seconds=n / FPS, fps=FPS, size=[2 * W + 2, 2 * H + 2], bytes=dst.stat().st_size,
                    runs=[dict(name=meta[k]["name"], folder=str(r), crashed=meta[k]["crashed"], flight_seconds=meta[k]["flight_seconds"],
                               gates_30s=meta[k]["gates_30s"], gates_shown=int(records[k]["passed"].sum()),
                               mean_speed_shown=float(meta[k]["speed"].mean())) for k, r in zip(pair, (a.a, a.b))])  # fmt: skip
        (out / f"{a.block}_{flight}.json").write_text(json.dumps(info, indent=1))
        print("wrote", dst, json.dumps(info["runs"]), dst.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()

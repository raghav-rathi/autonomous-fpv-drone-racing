"""Unreal smoke test: start N Project AirSim instances, render the circuit from a few poses, save a PNG sheet.

    $PY $FPVW/bin/airsim_smoke.py --gpus 0 --ipg 1 --out $FPVW/runs/unreal_smoke
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.environ["FPVW"], "src/fpv-racing"))
from fpv import track  # noqa: E402
from fpv.render_airsim import AirsimRenderer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, nargs="+", default=[0])
ap.add_argument("--ipg", type=int, default=1)
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
r = AirsimRenderer(gpus=a.gpus, instances_per_gpu=a.ipg, width=320, height=180, look="stock", startup_timeout=400)
start_s = time.time() - t0
print(f"started {r.n} instance(s) in {start_s:.1f} s; launches {r.launches}; failed {r.failed_launches}", flush=True)
gp, gy = track.circuit_arrays()
n = r.n
r.set_gates(np.arange(n), np.repeat(gp[None], n, 0), np.repeat(gy[None], n, 0))
# fly a straight line towards gate 1 (at x = 2 m, z = 1 m), level attitude
quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
frames = []
t0 = time.time()
for i in range(a.frames):
    pos = np.tile(np.array([-1.5 + 3.0 * i / a.frames, 0.0, 1.0]), (n, 1))
    pos[:, 1] += 0.1 * np.arange(n)
    frames.append(np.array(r.render(pos, quat)))
dt = time.time() - t0
fps = a.frames * n / dt
print(f"rendered {a.frames * n} frames in {dt:.1f} s: {fps:.1f} frames/s closed loop", flush=True)
f = np.stack(frames)  # [T, n, H, W, 3]
print("frame stats: shape", f.shape, "mean", float(f.mean()), "std", float(f.std()), flush=True)
magenta = (f[..., 0] > 150) & (f[..., 1] < 90) & (f[..., 2] > 110)
print("magenta gate pixels per frame (first, middle, last):", [int(magenta[i, 0].sum()) for i in (0, a.frames // 2, a.frames - 1)])
from PIL import Image  # noqa: E402

sheet = np.concatenate([f[i, 0] for i in np.linspace(0, a.frames - 1, 6).astype(int)], axis=1)
Image.fromarray(sheet).save(out / "smoke_sheet.png")
(out / "smoke.json").write_text(json.dumps({"instances": n, "startup_s": start_s, "fps_closed_loop": fps,
                                            "launches": {str(k): v for k, v in r.launches.items()},
                                            "failed_launches": r.failed_launches}, indent=1))
r.close()
print("wrote", out / "smoke_sheet.png")

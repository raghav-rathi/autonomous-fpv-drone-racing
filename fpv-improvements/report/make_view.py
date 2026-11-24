"""Draw data for the report's opening picture: the pilot's camera view of a track from in front of a gate, projected
with the project's own camera model (`fpv.perception.labels`), plus a 1 m ground grid.

    cd fpv-racing && ../fpv-improvements/.venv-test/bin/python ../fpv-improvements/report/make_view.py

Writes fpv-improvements/report/data/hero_view.json.
"""

import json
import math
from pathlib import Path

import numpy as np

from fpv import track
from fpv.perception import labels

LAYOUT, START = "circuit", 2  # in front of G3
BACK, SIDE, UP = 1.9, 0.22, 0.05  # camera position relative to the gate centre [m]
YAW_OFF, PITCH, ROLL = math.radians(-9.0), math.radians(10.0), math.radians(-7.0)


def quat(yaw, pitch, roll):
    """xyzw quaternion of Rz(yaw) Ry(pitch) Rx(roll)."""
    cy, sy, cp, sp, cr, sr = (f(a / 2) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    return np.array([cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr, cy * cp * cr + sy * sp * sr], np.float32)


tp, ty = (np.asarray(a) for a in track.circuit_arrays(track.resolve(LAYOUT)))
a = ty[START]
pos = (tp[START] - BACK * np.array([math.cos(a), math.sin(a), 0]) + SIDE * np.array([-math.sin(a), math.cos(a), 0]) + np.array([0, 0, UP])).astype(np.float32)
q = quat(a + YAW_OFF, PITCH, ROLL)


def proj(points):
    cam = np.asarray(labels.to_camera(pos, q, np.asarray(points, np.float32)))
    return np.asarray(labels.project(cam)), cam[:, 2]


gates = []
for i in range(6):
    left, up = np.array([-math.sin(ty[i]), math.cos(ty[i]), 0.0]), np.array([0, 0, 1.0])
    polys, ok = {}, True
    for name, hw in (("outer", 0.36), ("inner", 0.20)):
        uv, z = proj([tp[i] + sx * hw * left + sz * hw * up for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
        ok &= bool((z > 0.15).all())
        polys[name] = uv.round(2).tolist()
    c = np.mean(polys["outer"], 0)
    if ok and -80 < c[0] < 400 and -80 < c[1] < 260:
        gates.append(dict(i=i, depth=float(np.linalg.norm(tp[i] - pos)), **polys))

grid = []
for fixed in np.arange(-6.0, 14.01, 1.0):
    for axis in (0, 1):
        t = np.arange(-6.0, 14.01, 0.25)
        pts = np.zeros((len(t), 3))
        pts[:, axis], pts[:, 1 - axis] = t, fixed
        uv, z = proj(pts)
        run = []
        for p, zz in zip(uv, z):
            if zz > 0.35 and -200 < p[0] < 520 and -200 < p[1] < 380:
                run.append(p.round(1).tolist())
            else:
                if len(run) > 1:
                    grid.append(run)
                run = []
        if len(run) > 1:
            grid.append(run)
# the horizon: where far points of the floor project to
uv, _ = proj([[pos[0] + 500 * math.cos(a + YAW_OFF + d), pos[1] + 500 * math.sin(a + YAW_OFF + d), 0.0] for d in (0.9, -0.9)])
out = dict(layout=LAYOUT, start=START, gates=sorted(gates, key=lambda g: -g["depth"]), grid=grid, horizon=uv.round(1).tolist())
dst = Path(__file__).resolve().parent / "data" / "hero_view.json"
dst.write_text(json.dumps(out))
print("wrote", dst, "gates in view:", [(f"G{g['i'] + 1}", round(g["depth"], 1)) for g in out["gates"]], "grid lines", len(grid), "horizon", out["horizon"])

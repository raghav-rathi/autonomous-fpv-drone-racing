"""Bias of the size-based gate range over the image (numpy study, no simulator, a few seconds on a CPU).

    .venv-sim/bin/python scripts/check_size_range.py [--json out.json]

A 0.4 m square gate is placed at random around a camera with the FPV intrinsics (body tilted by up to 0.5 rad,
gate 1 to 12 m away, any heading) and projected exactly. Estimates of the centre distance from the 4 image corners:
  edge_px   1.07 * f * 0.4 / longest pixel edge, used as a DEPTH along the centre ray (`geometry.gate_pose` with
            size_range="edge_px", the published estimator)
  ang_max   0.4 / (2 tan(a / 2)), a = longest ANGULAR edge (angle between the rays of two corners)
  ang_pair  the same with a = the larger mean of the two pairs of opposite angular edges (size_range="angular")
Printed: relative error (estimate / truth - 1) by true distance and by off-axis angle, without and with corner noise.
``--json`` stores the curves over the off-axis angle (5 deg bins, gates beyond 4 m).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpv import track  # noqa: E402
from fpv.perception import detnoise, geometry, labels  # noqa: E402

N = 200_000
F, CX, CY = labels.intrinsics()
L = track.GATE_OPENING


def scenes(n, rng):
    yaw = rng.uniform(-np.pi, np.pi, n)
    roll, pitch = rng.uniform(-0.5, 0.5, n), rng.uniform(-0.5, 0.5, n)
    cy, sy, cr, sr, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    quat = np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                     cr * cp * cy + sr * sp * sy], -1)  # xyzw, ZYX
    pos = np.zeros((n, 3))
    d = rng.uniform(1.0, 12.0, n)
    bearing = yaw + rng.uniform(-1.15, 1.15, n)
    gp = np.stack([d * np.cos(bearing), d * np.sin(bearing), rng.uniform(-1.5, 1.5, n)], -1)[:, None]
    gy = rng.uniform(-np.pi, np.pi, (n, 1))
    return pos.astype(np.float32), quat.astype(np.float32), gp.astype(np.float32), gy.astype(np.float32)


def estimators(uv):
    """uv (n, 4, 2) px -> dict of centre-distance estimates (n,)."""
    xy = np.stack([(uv[..., 0] - CX) / F, (uv[..., 1] - CY) / F], -1)
    p0, p1, p2, p3 = xy[:, 0], xy[:, 1], xy[:, 2], xy[:, 3]
    d1, d2 = p2 - p0, p3 - p1
    den = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    s = ((p1 - p0)[:, 0] * d2[:, 1] - (p1 - p0)[:, 1] * d2[:, 0]) / np.where(np.abs(den) > 1e-9, den, 1e-9)
    ctr = p0 + s[:, None] * d1
    ray = np.concatenate([ctr, np.ones((len(ctr), 1))], -1)
    edge_px = np.linalg.norm(uv - np.roll(uv, -1, 1), axis=-1).max(-1)
    out = {"edge_px": np.linalg.norm(ray, axis=-1) * geometry.SIZE_BIAS * F * L / edge_px}
    b = np.concatenate([xy, np.ones((*xy.shape[:2], 1))], -1)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    chord = np.linalg.norm(b - np.roll(b, -1, 1), axis=-1)  # (n, 4): 2 sin(a / 2)
    ang = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
    out["ang_max"] = L / (2 * np.tan(ang.max(-1) / 2))
    pair = np.maximum(ang[:, 0] + ang[:, 2], ang[:, 1] + ang[:, 3]) / 2
    out["ang_pair"] = L / (2 * np.tan(pair / 2))
    return out


def table(title, err, key, edges, fmt):
    print(f"\n{title}")
    print(f"{'bin':>14} {'n':>7} " + " ".join(f"{k + ' med':>13} {k + ' p5..p95':>19}" for k in err))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (key >= lo) & (key < hi)
        if m.sum() < 50:
            continue
        cells = []
        for k, e in err.items():
            q = np.percentile(e[m], (5, 50, 95)) * 100
            cells.append(f"{q[1]:>+12.1f}% {f'{q[0]:+.1f}..{q[2]:+.1f}%':>19}")
        print(f"{fmt(lo, hi):>14} {int(m.sum()):>7} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="store the curves over the off-axis angle")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    pos, quat, gp, gy = scenes(N, rng)
    uv, inside, visible, dist, _ = (np.asarray(a) for a in detnoise.project_gates(pos, quat, gp, gy))
    keep = visible[:, 0] & (inside[:, 0].sum(-1) == 4)
    uv = np.asarray(labels.canonical_order(uv[keep, 0]))
    dist = dist[keep, 0]
    cam = np.asarray(labels.to_camera(pos[keep], quat[keep], gp[keep]))[:, 0]
    off_axis = np.degrees(np.arccos(cam[:, 2] / np.linalg.norm(cam, axis=-1)))
    far = dist >= 4
    print(f"{keep.sum()} gates fully in view of {N}; off-axis angle p50 {np.median(off_axis):.0f} deg, max {off_axis.max():.0f} deg")
    curves = {}
    for sigma in (0.0, 0.15, 0.3):
        est = estimators(uv + sigma * rng.standard_normal(uv.shape))
        err = {k: v / dist - 1 for k, v in est.items()}
        table(f"corner noise {sigma} px, by true distance [m]", err, dist, [1, 2.5, 4, 6, 8, 10, 12], lambda a, b: f"{a:g}-{b:g} m")
        table(f"corner noise {sigma} px, gates beyond 4 m, by off-axis angle [deg]", {k: v[far] for k, v in err.items()},
              off_axis[far], [0, 15, 30, 40, 50, 60, 70], lambda a, b: f"{a:g}-{b:g} deg")  # fmt: skip
        summary = {k: dict(mean=float(v[far].mean()), rms=float(np.sqrt((v[far] ** 2).mean())), worst=float(v[far].min()))
                   for k, v in err.items()}  # fmt: skip
        print("relative error beyond 4 m: " + ", ".join(f"{k} mean {100 * s['mean']:+.2f}% rms {100 * s['rms']:.1f}% worst {100 * s['worst']:+.1f}%"
                                                        for k, s in summary.items()))  # fmt: skip
        bins = [(lo, (off_axis[far] >= lo) & (off_axis[far] < lo + 5)) for lo in range(0, 60, 5)]
        curves[str(sigma)] = {
            k: [dict(angle=lo + 2.5, n=int(m.sum()), **{f"p{p}": float(np.percentile(v[far][m], p)) for p in (5, 50, 95)})
                for lo, m in bins if m.sum() > 200]
            for k, v in err.items()
        } | {"summary": summary}  # fmt: skip
    # what the two settings of gate_pose return for the same exact corners (blend of PnP and the size-based range)
    for mode in geometry.SIZE_RANGES:
        e = np.asarray(geometry.gate_pose(uv.astype(np.float32), size_range=mode)["dist"]) / dist - 1
        print(f"geometry.gate_pose(size_range={mode!r}), exact corners, beyond 4 m: mean {100 * e[far].mean():+.2f}%, "
              f"p5..p95 {100 * np.percentile(e[far], 5):+.1f}..{100 * np.percentile(e[far], 95):+.1f}%, worst {100 * e[far].min():+.1f}%")  # fmt: skip
    if args.json:
        Path(args.json).write_text(json.dumps(dict(gates=int(keep.sum()), curves=curves), indent=1))
        print("wrote", args.json)


if __name__ == "__main__":
    main()

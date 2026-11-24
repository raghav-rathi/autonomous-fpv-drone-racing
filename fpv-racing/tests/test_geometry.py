"""Gate pose from four image corners (`fpv.perception.geometry.gate_pose`), against exact projections.

    .venv-sim/bin/python -m pytest tests -q        # CPU, no simulator needed
"""

import numpy as np
import pytest

from fpv.perception import detnoise, geometry, labels


def _views(n: int, d_min: float, d_max: float, seed: int):
    """Exact corners of one gate per camera: (corners [m, 4, 2], centre in the camera frame [m, 3]) for the
    gates that are completely inside the image. Cameras are tilted by up to 0.4 rad in roll and pitch."""
    rng = np.random.default_rng(seed)
    yaw, roll, pitch = rng.uniform(-np.pi, np.pi, n), rng.uniform(-0.4, 0.4, n), rng.uniform(-0.4, 0.4, n)
    cy, sy, cr, sr, cp, sp = (f(a / 2) for a in (yaw, roll, pitch) for f in (np.cos, np.sin))
    quat = np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                     cr * cp * cy + sr * sp * sy], -1).astype(np.float32)  # fmt: skip
    d, bearing = rng.uniform(d_min, d_max, n), yaw + rng.uniform(-1.1, 1.1, n)
    gp = np.stack([d * np.cos(bearing), d * np.sin(bearing), rng.uniform(-1.2, 1.2, n)], -1)[:, None].astype(np.float32)
    gy = rng.uniform(-np.pi, np.pi, (n, 1)).astype(np.float32)
    pos = np.zeros((n, 3), np.float32)
    uv, inside, visible, _, _ = (np.asarray(a) for a in detnoise.project_gates(pos, quat, gp, gy))
    keep = visible[:, 0] & (inside[:, 0].sum(-1) == 4)
    cam = np.asarray(labels.to_camera(pos[keep], quat[keep], gp[keep]))[:, 0]
    return np.asarray(labels.canonical_order(uv[keep, 0])), cam


def _to_camera_frame(body_vec):
    return np.asarray(body_vec) @ np.asarray(geometry.CAM_TO_BODY)  # v_cam = CAM_TO_BODY^T v_body


@pytest.mark.parametrize("size_range", geometry.SIZE_RANGES)
def test_near_gate_centre_is_exact(size_range):
    """Where the pose is pure PnP (w_pnp = 1, gates the size-based range puts under 2.5 m) exact corners must give
    the centre, and close gates must be pure PnP. On a CPU the centre is exact to a fraction of a millimetre. A
    GPU's float32 solver leaves about a millimetre and fails on roughly one view in a thousand, which it marks
    with quality 0 (measured on an RTX 4090), so the bound is a centimetre on the views it calls usable."""
    corners, cam = _views(8000, 0.8, 1.6, seed=1)
    out = geometry.gate_pose(corners, size_range=size_range)
    err = np.linalg.norm(_to_camera_frame(out["centre"]) - cam, axis=-1)
    pnp = np.asarray(out["w_pnp"]) >= 1.0
    usable = pnp & (np.asarray(out["quality"]) > 0.05)
    assert len(err) > 1000 and pnp.mean() > 0.99 and usable.mean() > 0.95
    assert np.median(err[usable]) < 2e-3
    assert err[usable].max() < 1e-2


def test_angular_range_does_not_depend_on_image_position():
    """Beyond 4 m the range comes from the apparent size. A pinhole image stretches objects towards its edge, so a
    size measured in pixels reads off-axis gates too near (the published estimator: -18 % at 50-60 deg). The
    angular estimator must be right to a few percent everywhere."""
    corners, cam = _views(60000, 4.0, 12.0, seed=2)
    true = np.linalg.norm(cam, axis=-1)
    off_axis = np.degrees(np.arccos(cam[:, 2] / true))
    rel = np.asarray(geometry.gate_pose(corners, size_range="angular")["dist"]) / true - 1
    for lo, hi in ((0, 20), (20, 40), (40, 60)):
        m = (off_axis >= lo) & (off_axis < hi)
        assert m.sum() > 1000
        assert abs(np.median(rel[m])) < 0.02, f"median range error {np.median(rel[m]):+.3f} at {lo}-{hi} deg off-axis"
        assert np.percentile(np.abs(rel[m]), 95) < 0.06
    assert abs(rel.mean()) < 0.015


def test_angular_range_with_corner_noise():
    corners, cam = _views(60000, 4.0, 10.0, seed=3)
    noisy = corners + 0.15 * np.random.default_rng(4).standard_normal(corners.shape).astype(np.float32)
    rel = np.asarray(geometry.gate_pose(noisy, size_range="angular")["dist"]) / np.linalg.norm(cam, axis=-1) - 1
    assert abs(np.median(rel)) < 0.02
    assert np.sqrt((rel**2).mean()) < 0.05, "0.15 px of corner noise must not cost more than 5 % rms in range"

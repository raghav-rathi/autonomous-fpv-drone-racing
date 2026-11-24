"""A kinematic drone for estimator tests: no simulator, no rendering, runs on a CPU in seconds.

The drone follows a smooth path through the gates of a layout at constant speed, nose down by a constant pitch,
heading along the path. Every 20 ms the true gate corners are projected into the FPV camera
(`detnoise.project_gates`: the contract's visibility rule, plus its 70 % occlusion rule), optionally with Gaussian
corner noise and random misses, and handed to `estimator.est_update` together with the exact gyro and accelerometer
readings of the step. What comes back is the estimator's belief over time, next to the truth.

This isolates the estimator's logic (which gate is next, where it is) from the policy and the physics: the drone
keeps flying the right path whatever the estimator believes, so a wrong belief shows as a wrong belief and nothing
else. Closed-loop numbers need the simulator (`scripts/eval_est.py`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from fpv import track
from fpv.env import G
from fpv.perception import detnoise, estimator, labels

DT = 0.02


def path_through_gates(gates_pos, gates_yaw, start: int, n_gates: int, speed: float = 4.0, run_up: float = 1.5,
                       lateral: float = 0.0, samples: int = 400, up: float = 0.0, yaw0: float = 0.0):  # fmt: skip
    """Positions [T, 3], headings [T] and the true next gate [T] (list index) at 50 Hz: from ``run_up`` m before
    gate ``start`` (``lateral`` m to its left, ``up`` m above its centre, heading ``yaw0`` rad off its travel
    direction) through ``n_gates`` gates in order, cubic Hermite legs that arrive along the gates' travel
    directions. The path ends 1 m behind the last gate."""
    gp, gy = np.asarray(gates_pos, np.float64), np.asarray(gates_yaw, np.float64)
    idx = [(start + k) % len(gp) for k in range(n_gates)]
    d0 = np.array([np.cos(gy[idx[0]]), np.sin(gy[idx[0]]), 0.0])
    left0 = np.array([-np.sin(gy[idx[0]]), np.cos(gy[idx[0]]), 0.0])
    dl = np.array([np.cos(gy[idx[-1]]), np.sin(gy[idx[-1]]), 0.0])
    pts = [gp[idx[0]] - run_up * d0 + lateral * left0 + np.array([0.0, 0.0, up])] + [gp[i] for i in idx] + [gp[idx[-1]] + 1.0 * dl]
    yaws = [gy[idx[0]] + yaw0] + [gy[i] for i in idx] + [gy[idx[-1]]]
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    dense, leg_of = [], []
    for k in range(len(pts) - 1):
        p0, p1 = pts[k], pts[k + 1]
        chord = np.linalg.norm((p1 - p0)[:2])
        m0 = np.array([chord * np.cos(yaws[k]), chord * np.sin(yaws[k]), p1[2] - p0[2]])
        m1 = np.array([chord * np.cos(yaws[k + 1]), chord * np.sin(yaws[k + 1]), p1[2] - p0[2]])
        dense.append((2 * t**3 - 3 * t**2 + 1) * p0 + (t**3 - 2 * t**2 + t) * m0 + (-2 * t**3 + 3 * t**2) * p1 + (t**3 - t**2) * m1)
        leg_of.append(np.full(samples, k))
    dense, leg_of = np.concatenate(dense), np.concatenate(leg_of)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    s_t = np.arange(0.0, s[-1], speed * DT)
    pos = np.stack([np.interp(s_t, s, dense[:, i]) for i in range(3)], -1)
    leg = leg_of[np.clip(np.searchsorted(s, s_t), 0, len(leg_of) - 1)]
    tang = np.gradient(pos, axis=0)
    yaw = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
    # leg k ends at gate idx[k]; after the last gate the next one in the list is the target
    target = np.array([idx[k] if k < n_gates else (idx[-1] + 1) % len(gp) for k in leg])
    return pos.astype(np.float32), yaw.astype(np.float32), target.astype(np.int32)


def imu_of(pos, yaw, pitch: float = 0.0):
    """Exact per-step gyro [T, 3] and accelerometer [T, 3] (body frame) of a flight with attitude Rz(yaw) Ry(pitch);
    row 0 is unused (the estimator's first frame has dt = 0)."""
    vel = np.gradient(pos.astype(np.float64), DT, axis=0)
    yaw_rate = np.concatenate([[0.0], np.diff(yaw.astype(np.float64)) / DT])
    gyro = np.stack([-np.sin(pitch) * yaw_rate, np.zeros_like(yaw_rate), np.cos(pitch) * yaw_rate], -1)
    acc_w = np.zeros_like(vel)
    acc_w[1:] = np.diff(vel, axis=0) / DT
    acc_w[:, 2] += G
    ym = np.concatenate([[yaw[0]], (yaw[1:] + yaw[:-1]) / 2])
    c, s = np.cos(ym), np.sin(ym)
    hx, hy, hz = c * acc_w[:, 0] + s * acc_w[:, 1], -s * acc_w[:, 0] + c * acc_w[:, 1], acc_w[:, 2]
    cp, sp = np.cos(pitch), np.sin(pitch)
    acc_b = np.stack([cp * hx - sp * hz, hy, sp * hx + cp * hz], -1)
    return gyro.astype(np.float32), acc_b.astype(np.float32)


def quat_of(yaw, pitch: float = 0.0):
    """xyzw quaternion of Rz(yaw) Ry(pitch): heading yaw, nose down by pitch."""
    cy, sy, cp, sp = jnp.cos(yaw / 2), jnp.sin(yaw / 2), jnp.cos(pitch / 2), jnp.sin(pitch / 2)
    return jnp.stack([-sy * sp, cy * sp, sy * cp, cy * cp], -1)


def detections(pos, yaw, gates_pos, gates_yaw, pitch: float = 0.0):
    """Exact detections: corners (N, 6, 4, 2) in contract order, conf (N, 6) in {0, 1}, one slot per gate."""
    quat = quat_of(yaw, pitch)
    uv, _, visible, _, _ = detnoise.project_gates(pos, quat, gates_pos, gates_yaw)
    seen = visible & (detnoise.occluded_fraction(pos, quat, gates_pos, gates_yaw) < 0.7)
    return labels.canonical_order(uv), seen.astype(jnp.float32)


def fly(cfg: estimator.EstConfig, flights: list[dict], pitch: float = 0.0, noise_px: float = 0.0, miss_p: float = 0.0,
        seed: int = 0):  # fmt: skip
    """Run the estimator along a batch of kinematic flights: dicts with pos, yaw, target, gates_pos, gates_yaw and
    optionally track_pos, track_yaw (the nominal course given to the estimator; default the true gates). The
    shortest flight sets the length. ``noise_px``: Gaussian corner noise per axis; ``miss_p``: probability that a
    visible gate is not reported in a frame. Returns numpy arrays [T, N]: est_nxt, target, wrong (list index),
    pose_wrong (shown next gate more than max(0.5 m, 15 % of range) from the true next gate), locked, lock, relock,
    nvis, s_best, s_cur."""
    T = min(len(f["pos"]) for f in flights)
    pos = jnp.asarray(np.stack([f["pos"][:T] for f in flights], 1))  # [T, N, 3]
    yaw = jnp.asarray(np.stack([f["yaw"][:T] for f in flights], 1))
    target = jnp.asarray(np.stack([f["target"][:T] for f in flights], 1))
    imu = [imu_of(f["pos"][:T], f["yaw"][:T], pitch) for f in flights]
    gyro = jnp.asarray(np.stack([g for g, _ in imu], 1))
    acc = jnp.asarray(np.stack([a for _, a in imu], 1))
    gp = jnp.asarray(np.stack([f["gates_pos"] for f in flights]), jnp.float32)
    gy = jnp.asarray(np.stack([f["gates_yaw"] for f in flights]), jnp.float32)
    lp = jnp.asarray(np.stack([f.get("track_pos", f["gates_pos"]) for f in flights]), jnp.float32)
    ly = jnp.asarray(np.stack([f.get("track_yaw", f["gates_yaw"]) for f in flights]), jnp.float32)
    n = len(flights)

    @jax.jit
    def run(pos, yaw, target, gyro, acc, keys):
        def step(st, x):
            p, y, tg, w, a, dt, key = x
            corners, conf = detections(p, y, gp, gy, pitch)
            k1, k2 = jax.random.split(key)
            corners = corners + noise_px * jax.random.normal(k1, corners.shape)
            conf = conf * (jax.random.uniform(k2, conf.shape) >= miss_p)
            st, info = estimator.est_update(st, corners, conf, w, a, lp, ly, dt, cfg)
            Pc, Py, own, _ = estimator.gate_estimates(st, lp, ly, cfg)
            y_est = jnp.take_along_axis(Py, st.nxt[:, None], 1)[:, 0] + y  # travel direction of the shown next gate, world
            y_true = jnp.take_along_axis(gy, tg[:, None], 1)[:, 0]
            c_est = estimator.rotz(jnp.take_along_axis(Pc, st.nxt[:, None, None], 1)[:, 0], y) + p  # H -> world
            c_true = jnp.take_along_axis(gp, tg[:, None, None], 1)[:, 0]
            d = jnp.linalg.norm(c_true - p, axis=-1)
            up_true = jnp.asarray([-np.sin(pitch), 0.0, np.cos(pitch)], jnp.float32)
            c2_est = estimator.rotz(jnp.take_along_axis(Pc, ((st.nxt + 1) % 6)[:, None, None], 1)[:, 0], y) + p
            c2_true = jnp.take_along_axis(gp, ((tg + 1) % 6)[:, None, None], 1)[:, 0]
            obs = estimator.observation(st, lp, ly, jnp.zeros((n, 4)), cfg)
            rec = dict(est_nxt=st.nxt, target=tg, wrong=st.nxt != tg, locked=st.locked, relock=info["relock"],
                       lock=info["lock"], pose_wrong=jnp.linalg.norm(c_est - c_true, axis=-1) > jnp.maximum(0.5, 0.15 * d),
                       nvis=conf.sum(1), s_best=info["s_best"], s_cur=info["s_cur"], err=c_est - c_true, dist=d,
                       own_next=jnp.take_along_axis(own, st.nxt[:, None], 1)[:, 0],
                       age_next=jnp.take_along_axis(st.gage, st.nxt[:, None], 1)[:, 0], after_next_err=jnp.linalg.norm(c2_est - c2_true, axis=-1),
                       yaw_err=jnp.abs((y_est - y_true + jnp.pi) % (2 * jnp.pi) - jnp.pi), shown=c_est, shown_after=c2_est,
                       flags=obs[:, 43:46], tilt_err=jnp.degrees(jnp.arccos(jnp.clip(st.up @ up_true, -1.0, 1.0))))  # fmt: skip
            return st, rec

        dts = jnp.concatenate([jnp.zeros((1, n)), jnp.full((T - 1, n), DT)])
        _, rec = jax.lax.scan(step, estimator.est_init(n, cfg), (pos, yaw, target, gyro, acc, dts, keys))
        return rec

    keys = jax.random.split(jax.random.key(seed), T)
    return {k: np.asarray(v) for k, v in run(pos, yaw, target, gyro, acc, keys).items()}


def _flights_of(track_pos, track_yaw, starts, n_gates, jitter, rng, spawn: bool = False, **kw) -> list[dict]:
    out = []
    for s in starts:
        gp, gy = np.array(track_pos, np.float32), np.array(track_yaw, np.float32)
        if jitter:  # the environment's per-gate randomisation: +-0.3 m per axis, +-0.2 rad
            gp = gp + rng.uniform(-0.3, 0.3, gp.shape).astype(np.float32)
            gy = gy + rng.uniform(-0.2, 0.2, gy.shape).astype(np.float32)
        if spawn:  # the environment's standard spawn: 1-2 m before the gate, +-0.3 m off its axis, +-0.4 rad of yaw
            kw = kw | dict(run_up=rng.uniform(1.0, 2.0), lateral=rng.uniform(-0.3, 0.3), up=rng.uniform(-0.3, 0.3),
                           yaw0=rng.uniform(-0.4, 0.4))  # fmt: skip
        pos, yaw, target = path_through_gates(gp, gy, int(s), n_gates, **kw)
        out.append(dict(pos=pos, yaw=yaw, target=target, gates_pos=gp, gates_yaw=gy, track_pos=np.array(track_pos, np.float32),
                        track_yaw=np.array(track_yaw, np.float32), start=int(s), spawn={k: float(kw[k]) for k in ("run_up", "lateral", "up", "yaw0") if k in kw}))  # fmt: skip
    return out


def layout_flights(name: str, n_gates: int = 8, jitter: bool = False, seed: int = 0, repeats: int = 1, **kw) -> list[dict]:
    """``repeats`` flights per start gate of a named layout; with ``jitter`` every flight has its own gate shifts
    while the estimator is given the nominal layout, as in the environment."""
    tp, ty = track.circuit_arrays(track.resolve(name))
    rng = np.random.default_rng(seed)
    out = _flights_of(tp, ty, [s for _ in range(repeats) for s in range(6)], n_gates, jitter, rng, **kw)
    for f in out:
        f["layout"] = name
    return out


def random_flights(n: int, seed: int = 0, n_gates: int = 8, jitter: bool = True, **kw) -> list[dict]:
    """One flight on each of ``n`` generated tracks (`fpv.track.sample_tracks`), from a random start gate."""
    pos, yaw, ok = (np.asarray(a) for a in track.sample_tracks(jax.random.key(seed), 2 * n))
    pos, yaw = pos[ok][:n], yaw[ok][:n]
    rng = np.random.default_rng(seed)
    out = []
    for tp, ty in zip(pos, yaw):
        out += _flights_of(tp, ty, [rng.integers(6)], n_gates, jitter, rng, **kw)
    for f in out:
        f["layout"] = "random"
    return out


def hovering(flights: list[dict], seconds: float = 4.0) -> list[dict]:
    """The same flights with the drone held at its first pose: what the estimator believes if the pilot waits."""
    steps = int(round(seconds / DT))
    return [f | dict(pos=np.repeat(f["pos"][:1], steps, 0), yaw=np.repeat(f["yaw"][:1], steps, 0),
                     target=np.repeat(f["target"][:1], steps, 0)) for f in flights]  # fmt: skip

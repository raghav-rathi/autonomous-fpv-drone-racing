"""Hypothesis table of the estimator's FIRST frame for a kinematic start pose (debug aid, CPU).

    cd fpv-racing && ../fpv-improvements/.venv-test/bin/python ../fpv-improvements/tests/hyp_table.py slalom 3 [angular]
"""

import math
import sys

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "tests")
import kinematic as K  # noqa: E402

from fpv import track  # noqa: E402
from fpv.perception import estimator as E, geometry  # noqa: E402

name, start = sys.argv[1], int(sys.argv[2])
size_range = sys.argv[3] if len(sys.argv) > 3 else "edge_px"
cfg = E.EstConfig(place_mem_w=0.3, rescue_after_next=False, size_range=size_range)
gp, gy = track.circuit_arrays(track.resolve(name))
pos, yaw, target = K.path_through_gates(gp, gy, start, 2)
p, y = jnp.asarray(pos[:1]), jnp.asarray(yaw[:1])
gpj, gyj = jnp.asarray(gp)[None], jnp.asarray(gy)[None]
corners, conf = K.detections(p, y, gpj, gyj)
T = E.tilt_matrix(jnp.asarray([[0.0, 0.0, 1.0]]))
det = geometry.gate_pose(corners, cfg.refine_iters, cfg.size_range)
q = det["quality"] * (conf > cfg.conf_min)
dval = q > cfg.q_min
dc = E._apply(T[:, None], det["centre"])
nH = E._apply(T[:, None], det["normal"])
dyaw = jnp.arctan2(nH[..., 1], nH[..., 0])
wpnp = det["w_pnp"]
gH = E.rotz(gpj - p[:, None], -y[:, None])
kk, N = conf.shape[1], E.N_GATES
th_h = E.wrap(dyaw[:, :, None, None] + math.pi * jnp.arange(2) - gyj[:, None, :, None]).reshape(1, -1)
lp = jnp.broadcast_to(gpj[:, None, :, None, :], (1, kk, N, 2, 3)).reshape(1, -1, 3)
anchor = jnp.broadcast_to(dc[:, :, None, None, :], (1, kk, N, 2, 3)).reshape(1, -1, 3)
t_h = anchor - E.rotz(lp, th_h)
M = th_h.shape[1]
pL = jnp.broadcast_to(gpj[:, None, None], (1, M, kk, N, 3)).reshape(1, M, -1, 3)
yL = jnp.broadcast_to(gyj[:, None, None], (1, M, kk, N)).reshape(1, M, -1)
pH = jnp.broadcast_to(dc[:, None, :, None], (1, M, kk, N, 3)).reshape(1, M, -1, 3)
wy = jnp.broadcast_to(wpnp[:, None, :, None], (1, M, kk, N)).reshape(1, M, -1)
th_r, t_r = th_h, t_h
for tau_b in (0.35, 0.2):
    _, _, hit, py = E._score(cfg, dc, dyaw, dval, anchor, th_r, t_r, gpj, gyj, T, 0.5, tau_b, wy_det=wpnp)
    w = hit.astype(jnp.float32).reshape(1, M, -1)
    yH = E._resolve(dyaw[:, None, :, None], py[:, :, None, :]).reshape(1, M, -1)
    th_r, t_r = E._kabsch(w, pL, yL, pH, yH, wy, cfg.kappa_yaw, th_h)
s_h, inl, hit, _ = E._score(cfg, dc, dyaw, dval, anchor, th_r, t_r, gpj, gyj, T, 0.6, 0.12, wy_det=wpnp)
hval = jnp.broadcast_to((dval & (wpnp > 0.3))[:, :, None, None], (1, kk, N, 2)).reshape(1, -1)
bonus = jnp.broadcast_to(jnp.arange(2) == 0, (1, kk, N, 2)).reshape(1, -1)
s_tot = np.asarray(jnp.where(hval, s_h + 0.2 * bonus, -1e3))[0]
pc_h, py_h = E.place(gpj[:, None], gyj[:, None], th_r, t_r)
n_h, cost_h = E._geo_next(cfg, pc_h, py_h, T)
hitd = np.asarray(hit.any(-1))[0]
hitg = np.asarray(hit)[0]
print(f"{name}, start before G{start + 1}, range estimator {size_range}; true placement yaw {-float(y[0]):.2f}")
print("true gates in H:", np.round(np.asarray(gH)[0], 2).tolist())
for d in range(kk):
    if bool(dval[0, d]):
        print(f"  det of G{d + 1}: centre {np.round(np.asarray(dc)[0, d], 2).tolist()} measured dist {float(det['dist'][0, d]):.2f} "
              f"(true {float(np.linalg.norm(np.asarray(gH)[0, d])):.2f}) yaw {float(dyaw[0, d]):.2f} wpnp {float(wpnp[0, d]):.2f}")
for h in np.argsort(-s_tot)[:8]:
    kq, rem = divmod(int(h), N * 2)
    j, f = divmod(rem, 2)
    pairs = [f"det G{a + 1}->list G{int(np.argmax(hitg[h, a])) + 1}" for a in np.flatnonzero(hitd[h])]
    print(f"  anchor det G{kq + 1} = list G{j + 1} f={f}: score {s_tot[h]:.2f} inliers {int(inl[0, h])} [{', '.join(pairs)}] "
          f"next=G{int(n_h[0, h]) + 1} th {float(th_r[0, h]):.2f}")

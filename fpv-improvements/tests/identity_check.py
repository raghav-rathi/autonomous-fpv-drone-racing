"""Does the modified estimator, with every v6 option off, behave exactly like the published one?

    cd fpv-racing
    PY=../fpv-improvements/.venv-test/bin/python
    rm -rf /tmp/fpv_orig && mkdir -p /tmp/fpv_orig && git -C .. archive published fpv-racing/fpv | tar -x -C /tmp/fpv_orig
    $PY ../fpv-improvements/tests/identity_check.py run /tmp/fpv_orig/fpv-racing /tmp/fpv_orig/out.npz   # published code
    $PY ../fpv-improvements/tests/identity_check.py run . /tmp/fpv_orig/new.npz                           # this tree
    $PY ../fpv-improvements/tests/identity_check.py compare /tmp/fpv_orig/out.npz /tmp/fpv_orig/new.npz

Both runs fly the same 72 kinematic flights (six layouts, every start gate, shifted gates, 0.15 px corner noise,
2 % misses) with the estimator configuration of the published policy and store every decision and the filter state
of every step. ``compare`` demands identical decisions and prints the largest difference of the float states.
"""

import sys
from pathlib import Path

import numpy as np

mode = sys.argv[1]
if mode == "run":
    root, out = sys.argv[2], sys.argv[3]
    sys.path.insert(0, str(Path(root).resolve()))  # the fpv package under test
    sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "fpv-racing" / "tests"))
    import jax
    import jax.numpy as jnp
    import kinematic as K

    import fpv
    from fpv import track
    from fpv.perception import estimator

    print("fpv package:", Path(fpv.__file__).parent)
    cfg = estimator.EstConfig(place_mem_w=0.3, rescue_after_next=False)
    flights = [f for name in track.SCENARIOS for f in K.layout_flights(name, jitter=True, seed=21, repeats=2)]
    T = min(len(f["pos"]) for f in flights)
    n = len(flights)
    pos = jnp.asarray(np.stack([f["pos"][:T] for f in flights], 1))
    yaw = jnp.asarray(np.stack([f["yaw"][:T] for f in flights], 1))
    pitch = float(np.radians(8.0))
    imu = [K.imu_of(f["pos"][:T], f["yaw"][:T], pitch) for f in flights]
    gyro = jnp.asarray(np.stack([g for g, _ in imu], 1))
    acc = jnp.asarray(np.stack([a for _, a in imu], 1))
    gp = jnp.asarray(np.stack([f["gates_pos"] for f in flights]))
    gy = jnp.asarray(np.stack([f["gates_yaw"] for f in flights]))
    lp = jnp.asarray(np.stack([f["track_pos"] for f in flights]))
    ly = jnp.asarray(np.stack([f["track_yaw"] for f in flights]))

    @jax.jit
    def run(keys):
        def step(st, x):
            p, y, w, a, dt, key = x
            corners, conf = K.detections(p, y, gp, gy, pitch)
            k1, k2 = jax.random.split(key)
            corners = corners + 0.15 * jax.random.normal(k1, corners.shape)
            conf = conf * (jax.random.uniform(k2, conf.shape) >= 0.02)
            st, info = estimator.est_update(st, corners, conf, w, a, lp, ly, dt, cfg)
            obs = estimator.observation(st, lp, ly, jnp.zeros((n, 4)), cfg)
            return st, dict(nxt=st.nxt, locked=st.locked, lock=info["lock"], relock=info["relock"], passed=info["passed"],
                            geo_jump=info["geo_jump"], gage=st.gage, x=st.x, up=st.up, gy=st.gy, pth=st.pth, pt=st.pt,
                            bias=st.bias, s_best=info["s_best"], obs=obs)  # fmt: skip

        dts = jnp.concatenate([jnp.zeros((1, n)), jnp.full((T - 1, n), K.DT)])
        return jax.lax.scan(step, estimator.est_init(n, cfg), (pos, yaw, gyro, acc, dts, keys))[1]

    rec = {k: np.asarray(v) for k, v in run(jax.random.split(jax.random.key(4), T)).items()}
    np.savez(out, **rec)
    print(f"{n} flights x {T} steps -> {out}; relocks {int(rec['relock'].sum())}, passes {int(rec['passed'].sum())}")
else:
    a, b = dict(np.load(sys.argv[2])), dict(np.load(sys.argv[3]))
    ok = True
    for k in a:
        if a[k].dtype.kind in "bi":
            same = np.array_equal(a[k], b[k])
            ok &= same
            print(f"{k:>9}: {'identical' if same else f'DIFFERENT in {int((a[k] != b[k]).sum())} of {a[k].size} entries'}")
        else:
            d = np.abs(a[k] - b[k])
            d = d[np.isfinite(d)]
            print(f"{k:>9}: max |difference| {d.max():.3g}   (values up to {np.abs(a[k][np.isfinite(a[k])]).max():.3g})")
    print("decisions identical" if ok else "DECISIONS DIFFER")
    sys.exit(0 if ok else 1)

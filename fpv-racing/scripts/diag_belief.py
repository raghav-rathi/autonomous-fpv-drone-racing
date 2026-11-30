"""Belief traces of the perception pipeline (stage-4 harness: detection-noise model, no rendering).

    CUDA_VISIBLE_DEVICES=0 .venv-sim/bin/python scripts/diag_belief.py --block figure8 --cond perfect \
        --out runs/diag/belief/figure8_perfect.npz

Flies ``--episodes`` flights of one block with an est-policy checkpoint, built as `scripts/eval_est.py` builds its
episodes (env config of the policy checkpoint, stick noise off, standard spawns, 30 s):

    random     key --seed: the flights of eval_est's random block
    <layout>   that layout alone, key --seed + 20 (eval_est flies the six layouts in one batch, so these are other
               flights than its scenario of that name)
    layouts    the six layouts in one batch of 6 x --episodes, key --seed + 20: flight i is flight i of eval_est's
               scenarios (``--flights`` keeps only some of them; the whole batch is flown)

With ``--acro`` (a split-S checkpoint) ``random`` flies the checkpoint's own track; with ``--seed 7100`` these are
the flights of `scripts/acro_est.py`. Stored per step and flight, where the drone was and what the estimator believed:

    pos [T,N,3], yaw [T,N]        true position and heading (state the action of step t was computed from)
    target, est_nxt [T,N]         true next gate and the list index the estimator shows as next
    gates_w [T,N,6,3]             estimated centre of every list gate, moved to the world frame with the TRUE pose
    gates_yaw_w [T,N,6]           estimated travel direction of every list gate in the world frame
    own [T,N,6]                   the estimate comes from a tracked gate (else from the list placement)
    after_next_err [T,N]          distance between the shown after-next gate and the true one [m]
    tilt_err [T,N], v_err [T,N]   error of the estimated up vector [deg] and of the estimated body velocity [m/s]
    action [T,N,4], speed [T,N]   the policy's sticks and the true speed
    est_obs [T,N,46]              with --obs: the policy's inputs (`fpv.perception.estimator.observation`)
    locked, wrong, pose_wrong     as in eval_est (pose_wrong: shown next gate > max(0.5 m, 15 % of range) off)
    u_lock, u_relock, u_geo_jump, u_pass   estimator events of the update that followed step t
    s_best [T,N]                  best hypothesis score of that update; ndet, nmatch: valid / matched detections
    passed, outcome, ended, alive as in eval_est
    gates_pos, gates_yaw [N,6,..] the episode's gates; track_pos, track_yaw: the nominal list given to the estimator
    flight_idx [N]                the flight's index in the batch

``--est field=value`` overrides the estimator config of the checkpoint (``--est v6``: the v6 preset);
``--known-start`` announces the first gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from eval_est import make_policy  # noqa: E402
from fpv import track  # noqa: E402
from fpv.env import quat_to_mat  # noqa: E402
from fpv.env_est import EstEnv, condition  # noqa: E402
from fpv.perception import estimator  # noqa: E402


def make_rollout(env: EstEnv, act, with_obs: bool = False):
    @jax.jit
    def rollout(key):
        state, full = env.reset(key)

        def step(carry, _):
            state, full, alive = carry
            race, est = state.race, state.est
            action = act(full, race)
            s = race.data.states
            pos, R = s.pos[:, 0], quat_to_mat(s.quat[:, 0])
            yaw = jnp.arctan2(R[:, 1, 0], R[:, 0, 0])
            Pc, Py, own, T = estimator.gate_estimates(est, race.track_pos, race.track_yaw, env.ecfg.est)
            gates_w = estimator.rotz(Pc, yaw[:, None]) + pos[:, None]  # H -> world with the true pose
            v_err = jnp.linalg.norm(estimator.velocity_body(est) - jnp.einsum("nji,nj->ni", R, s.vel[:, 0]), axis=-1)
            gate = jnp.take_along_axis(race.gates_pos, race.target[:, None, None], 1)[:, 0]
            c_true = jnp.einsum("nji,nj->ni", R, gate - pos)
            c_est = jnp.einsum("nji,nj->ni", T, jnp.take_along_axis(Pc, est.nxt[:, None, None], 1)[:, 0])
            d_true = jnp.linalg.norm(c_true, axis=-1)
            gate2 = jnp.take_along_axis(race.gates_pos, ((race.target + 1) % 6)[:, None, None], 1)[:, 0]
            c2_est = jnp.take_along_axis(gates_w, ((est.nxt + 1) % 6)[:, None, None], 1)[:, 0]
            tilt_err = jnp.degrees(jnp.arccos(jnp.clip((est.up * R[:, 2, :]).sum(-1), -1.0, 1.0)))
            rec = dict(
                pos=pos.astype(jnp.float16), yaw=yaw.astype(jnp.float16), target=race.target.astype(jnp.int8),
                est_nxt=est.nxt.astype(jnp.int8), gates_w=gates_w.astype(jnp.float16), own=own, alive=alive,
                gates_yaw_w=estimator.wrap(Py + yaw[:, None]).astype(jnp.float16), v_err=v_err.astype(jnp.float16),
                action=action.astype(jnp.float16),
                locked=est.locked & alive, wrong=(est.nxt != race.target) & alive,
                pose_wrong=(jnp.linalg.norm(c_est - c_true, axis=-1) > jnp.maximum(0.5, 0.15 * d_true)) & alive,
                speed=jnp.linalg.norm(s.vel[:, 0], axis=-1).astype(jnp.float16), tilt_err=tilt_err.astype(jnp.float16),
                after_next_err=jnp.linalg.norm(c2_est - gate2, axis=-1).astype(jnp.float16),
            )  # fmt: skip
            if with_obs:
                rec["est_obs"] = full[:, : estimator.EST_OBS_DIM].astype(jnp.float16)
            state2, full2, _, _, info = env.step_core_est(state, action, reset_done=False)
            e = info["percep"]["est"]
            over = info["terminated"] | info["truncated"]
            outcome = jnp.where(info["crash_gate"], 1, jnp.where(info["ground"], 2, jnp.where(info["oob"], 3, 0)))
            rec |= dict(
                u_lock=e["lock"] & alive, u_relock=e["relock"] & alive, u_geo_jump=e["geo_jump"] & alive,
                u_pass=e["passed"] & alive, s_best=e["s_best"].astype(jnp.float16),
                ndet=e["valid"].sum(1).astype(jnp.int8), nmatch=e["matched"].any(1).sum(1).astype(jnp.int8),
                passed=info["passed"] & alive, outcome=outcome.astype(jnp.int8), ended=alive & over,
            )  # fmt: skip
            return (state2, full2, alive & ~over), rec

        race0 = state.race
        _, rec = jax.lax.scan(step, (state, full, jnp.ones(env.cfg.n_envs, bool)), None, env.cfg.max_steps)
        return rec, dict(gates_pos=race0.gates_pos, gates_yaw=race0.gates_yaw, track_pos=race0.track_pos,
                         track_yaw=race0.track_yaw)  # fmt: skip

    return rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl")
    ap.add_argument("--block", default="random", help="random, a name in fpv.track.SCENARIOS, or layouts")
    ap.add_argument("--cond", default="perfect")
    ap.add_argument("--episodes", type=int, default=2048, help="flights per block")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--flights", default=None, help="store only these flights of the batch (comma-separated indices)")
    ap.add_argument("--acro", action="store_true", help="register the acrobatic layouts (fpv.acro) first")
    ap.add_argument("--known-start", action="store_true")
    ap.add_argument("--est", nargs="*", default=[], metavar="field=value")
    ap.add_argument("--obs", action="store_true", help="also store the policy's 46 inputs of every step (est_obs)")
    ap.add_argument("--out", required=True, help=".npz")
    args = ap.parse_args()
    if args.acro and args.block == "layouts":
        ap.error("--block layouts is the six flat layouts of scripts/eval_est.py, which runs without --acro")
    if args.acro:
        from fpv import acro

        acro.register()
    act, env_cfg, p_ecfg = make_policy(args.policy)
    from check_estimator_sweep import parse_variant

    est_cfg = dataclasses.replace(p_ecfg.est if p_ecfg is not None else condition("x1").est,
                                  **parse_variant(",".join(args.est)))  # fmt: skip
    env_cfg = dataclasses.replace(env_cfg, rand_action_noise=0.0, p_wide=0.0, n_envs=args.episodes)
    ecfg = dataclasses.replace(condition(args.cond), known_start=args.known_start, est=est_cfg)
    names = None
    if args.block == "layouts":  # tiled as eval_est.py tiles its scenarios
        names = list(track.SCENARIOS)
        layouts = [track.circuit_arrays(track.resolve(n)) for n in names]
        E = args.episodes
        circuit = (np.repeat(np.stack([p for p, _ in layouts]), E, 0), np.repeat(np.stack([y for _, y in layouts]), E, 0))
        env_cfg = dataclasses.replace(env_cfg, n_envs=len(names) * E)
    else:
        circuit = None if args.block == "random" else args.block
    env = EstEnv(env_cfg, ecfg, circuit=circuit)
    t0 = time.time()
    rec, ep = jax.device_get(make_rollout(env, act, args.obs)(jax.random.key(args.seed + (0 if circuit is None else 20))))
    gates = rec["passed"].sum(0)
    crashed = (rec["ended"] & (rec["outcome"] > 0)).any(0)
    summary = dict(block=args.block, cond=args.cond, episodes=args.episodes, seed=args.seed, policy=args.policy,
                   known_start=args.known_start, est=dataclasses.asdict(est_cfg), wall_s=round(time.time() - t0, 1),
                   frac_3_laps=float((gates >= 18).mean()), frac_1_lap=float((gates >= 6).mean()),
                   crash_rate=float(crashed.mean()), wrong_step_frac=float(rec["wrong"][rec["alive"]].mean()),
                   pose_wrong_step_frac=float(rec["pose_wrong"][rec["alive"]].mean()), layouts=names)  # fmt: skip
    idx = np.arange(env_cfg.n_envs)
    if args.flights:
        idx = np.array([int(i) for i in args.flights.split(",")])
        rec, ep = {k: v[:, idx] for k, v in rec.items()}, {k: v[idx] for k, v in ep.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **rec, **ep, flight_idx=idx, summary=json.dumps(summary))
    print(json.dumps({k: v for k, v in summary.items() if k != "est"}), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()

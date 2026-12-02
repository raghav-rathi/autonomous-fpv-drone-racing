"""Read a belief trace (`scripts/diag_belief.py`) and show how flights fail.

    .venv-sim/bin/python scripts/diag_belief_plot.py runs/diag/belief/figure8_perfect.npz --out runs/diag/belief/figure8_perfect

Writes ``<out>_stats.json`` (failure taxonomy, below) and ``<out>_sheet.png``: top-down views of failed flights
with the path coloured by the estimator's belief (grey: right; orange: wrong list index but the shown gate is where
the true next gate is; red: the shown next gate is somewhere else), dashed lines from the drone to the gate shown
as next at the moments the belief changes, stars at (re)locks, diamonds at next-gate jumps, a cross at the crash.

Taxonomy, per failed flight (fewer than 18 gates):
  outcome        gate crash / ground / out of bounds / flew the full 30 s
  phase          gates passed before the failure began: 0 = at the start
  belief         pose_wrong within the 0.5 s before the crash (crashes) or share of steps with pose_wrong (others)
  first_wrong    how the first pose_wrong run began: at the first lock, right after a true gate pass (the estimate
                 of the new next gate is off), after an estimator pass event without a true pass (phantom pass),
                 after a relock or next-gate jump, or other
  slow           share of steps under 0.7 m/s, the standstill speed of the estimator's stall rule

``--completed-by OTHER.npz``, a trace of the same flights under another estimator, keeps the failures the other
estimator flew three laps on: the flights this one loses against it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

OUTCOME = ("time_limit", "gate_crash", "ground", "out_of_bounds")


def first_run(mask, min_len=3):
    """Start index of the first run of >= min_len True values, or -1."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if e - s >= min_len:
            return int(s)
    return -1


def classify(z, e, dt=0.02):
    alive = z["alive"][:, e]
    T = int(alive.sum())
    gates = int(z["passed"][:, e].sum())
    ended = z["ended"][:, e]
    oc = int(z["outcome"][ended.argmax(), e]) if ended.any() else 0
    pw, wr = z["pose_wrong"][:T, e], z["wrong"][:T, e]
    s = first_run(pw)
    how = None
    if s >= 0:
        lo = max(s - 15, 0)
        if s <= 2:
            how = "first_lock"
        elif z["passed"][lo : s + 1, e].any():
            how = "after_true_pass"
        elif z["u_pass"][lo : s + 1, e].any():
            how = "phantom_pass"
        elif z["u_relock"][lo : s + 1, e].any() or z["u_geo_jump"][lo : s + 1, e].any():
            how = "after_relock_or_jump"
        else:
            how = "other"
    return dict(
        flight=int(e), gates=gates, outcome=OUTCOME[oc], t_end=round(T * dt, 2),
        pose_wrong_frac=float(pw.mean()) if T else 0.0, wrong_frac=float(wr.mean()) if T else 0.0,
        pose_wrong_before_crash=bool(pw[max(T - 26, 0) : T].any()) if oc > 0 else None,
        first_pose_wrong_s=round(s * dt, 2) if s >= 0 else None, first_wrong=how,
        gates_before_first_wrong=int(z["passed"][:s, e].sum()) if s >= 0 else None,
        index_wrong_at_start=bool(wr[: min(5, T)].any()), relocks=int(z["u_relock"][:T, e].sum()),
        jumps=int(z["u_geo_jump"][:T, e].sum()), phantom_passes=int((z["u_pass"][:T, e] & ~z["passed"][:T, e]).sum()),
        slow_frac=float((z["speed"][:T, e].astype(np.float32) < 0.7).mean()) if T else 0.0,
    )  # fmt: skip


def draw(ax, z, e, dt=0.02, t_max=None):
    alive = z["alive"][:, e]
    T = int(alive.sum())
    if t_max is not None:
        T = min(T, int(t_max / dt))
    pos = z["pos"][:T, e].astype(np.float32)
    gp, gy = z["gates_pos"][e], z["gates_yaw"][e]
    for j in range(6):
        left = np.array([-np.sin(gy[j]), np.cos(gy[j])])
        a, b = gp[j, :2] - 0.36 * left, gp[j, :2] + 0.36 * left
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#b3128c", lw=3, solid_capstyle="butt", zorder=3)
        d = 0.45 * np.array([np.cos(gy[j]), np.sin(gy[j])])
        ax.annotate("", xy=gp[j, :2] + d, xytext=gp[j, :2], arrowprops=dict(arrowstyle="-|>", color="#b3128c", lw=1), zorder=3)
        ax.text(*(gp[j, :2] - 0.9 * d + 0.25 * left), f"G{j + 1}", fontsize=7, color="#b3128c", ha="center", va="center")
    state = np.where(z["pose_wrong"][:T, e], 2, np.where(z["wrong"][:T, e], 1, 0))
    seg = np.stack([pos[:-1, :2], pos[1:, :2]], 1)
    cols = np.array(["#8a8f98", "#f59e0b", "#dc2626"])[state[:-1]]
    ax.add_collection(LineCollection(seg, colors=cols, linewidths=1.6, zorder=4))
    ax.plot(*pos[0, :2], "o", ms=5, color="k", zorder=6)
    # the gate shown as next (and after next) at the moments the belief index changes, and once at the start
    nxt = z["est_nxt"][:T, e]
    change = np.flatnonzero(np.concatenate([[True], nxt[1:] != nxt[:-1]]))
    for t in change[:14]:
        g = z["gates_w"][t, e].astype(np.float32)
        ok = not z["pose_wrong"][t, e]
        ax.plot([pos[t, 0], g[nxt[t], 0]], [pos[t, 1], g[nxt[t], 1]], ls="--", lw=0.7, color="#16a34a" if ok else "#dc2626", zorder=2)
        ax.plot(*g[nxt[t], :2], "s", ms=4, mfc="none", mec="#16a34a" if ok else "#dc2626", zorder=5)
        ax.plot(*g[(nxt[t] + 1) % 6, :2], "s", ms=3, mfc="none", mec="#2563eb", zorder=5)
        ax.plot([g[nxt[t], 0], g[(nxt[t] + 1) % 6, 0]], [g[nxt[t], 1], g[(nxt[t] + 1) % 6, 1]], ls=":", lw=0.6, color="#2563eb", zorder=2)
    for key, mk, col in (("u_relock", "*", "#111827"), ("u_geo_jump", "D", "#7c3aed")):
        tt = np.flatnonzero(z[key][:T, e])
        ax.plot(pos[tt, 0], pos[tt, 1], mk, ms=6 if mk == "*" else 4, color=col, zorder=7, ls="none")
    tt = np.flatnonzero(z["passed"][:T, e])
    ax.plot(pos[tt, 0], pos[tt, 1], ".", ms=4, color="#16a34a", zorder=7, ls="none")
    if z["ended"][:, e].any() and z["outcome"][z["ended"][:, e].argmax(), e] > 0 and (t_max is None or T == int(alive.sum())):
        ax.plot(*pos[-1, :2], "x", ms=8, mew=2, color="#dc2626", zorder=8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    lo, hi = gp[:, :2].min(0) - 1.6, gp[:, :2].max(0) + 1.6
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20, help="failed flights on the sheet")
    ap.add_argument("--t-max", type=float, default=None, help="draw only the first seconds of each flight")
    ap.add_argument("--only", default=None, help="keep failures with this first_wrong / outcome label on the sheet")
    ap.add_argument("--completed-by", default=None, help="trace of the same flights: keep the failures it completed")
    ap.add_argument("--layout", default=None, help="keep the failures on this layout (a --block layouts trace)")
    args = ap.parse_args()
    z = dict(np.load(args.trace, allow_pickle=False))
    summary = json.loads(str(z.pop("summary")))
    fidx = z.pop("flight_idx", None)
    gates = z["passed"].sum(0)
    failed = np.flatnonzero(gates < 18)
    if args.completed_by:
        o = np.load(args.completed_by, allow_pickle=False)
        if not np.array_equal(o["gates_pos"], z["gates_pos"]):
            raise SystemExit(f"{args.completed_by} holds other flights than {args.trace}")
        failed = failed[o["passed"].sum(0)[failed] >= 18]
    rows = [classify(z, e) for e in failed]
    if fidx is not None:
        for r in rows:
            r["batch_flight"] = int(fidx[r["flight"]])
            if summary.get("layouts"):
                r["layout"] = summary["layouts"][r["batch_flight"] // summary["episodes"]]
    if args.layout:
        rows = [r for r in rows if r.get("layout") == args.layout]
    n = z["alive"].shape[1]

    def count(key, sel=rows):
        out: dict = {}
        for r in sel:
            out[str(r[key])] = out.get(str(r[key]), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    crashes = [r for r in rows if r["outcome"] != "time_limit"]
    stats = dict(
        summary={k: v for k, v in summary.items() if k != "est"}, completed_by=args.completed_by, flights=n,
        failed=len(rows), failed_frac=len(rows) / n, outcome=count("outcome"), first_wrong=count("first_wrong"),
        by_layout=count("layout") if rows and "layout" in rows[0] else None,
        first_wrong_of_crashes=count("first_wrong", crashes),
        crashes_with_pose_wrong_before=sum(bool(r["pose_wrong_before_crash"]) for r in crashes),
        gates_before_first_wrong=count("gates_before_first_wrong"),
        index_wrong_at_start_all_flights=float(z["wrong"][:5].any(0).mean()),
        index_wrong_at_start_failed=float(np.mean([r["index_wrong_at_start"] for r in rows])) if rows else None,
        pose_wrong_at_start_all_flights=float(z["pose_wrong"][:5].any(0).mean()),
        locked_at_step0=float(z["locked"][0].mean()),
        t_end_failed_s=dict(zip(("p25", "p50", "p75"), np.percentile([r["t_end"] for r in rows], (25, 50, 75)).round(2).tolist())) if rows else None,
        rows=rows,
    )  # fmt: skip
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "rows"}, indent=1))
    pick = [r for r in rows if args.only in (None, r["first_wrong"], r["outcome"])][: args.n]
    if not pick:
        return
    cols = 5
    nr = -(-len(pick) // cols)
    fig, axes = plt.subplots(nr, cols, figsize=(3.5 * cols, 3.3 * nr), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), pick):
        ax.axis("on")
        draw(ax, z, r["flight"], t_max=args.t_max)
        ax.set_title(f"{r.get('layout', '')} #{r.get('batch_flight', r['flight'])} {r['outcome']} at {r['t_end']} s, "
                     f"{r['gates']} gates\nfirst wrong: {r['first_wrong']} at {r['first_pose_wrong_s']} s", fontsize=7)  # fmt: skip
    fig.tight_layout()
    fig.savefig(f"{out}_sheet.png", dpi=110)
    print("wrote", f"{out}_sheet.png")


if __name__ == "__main__":
    main()

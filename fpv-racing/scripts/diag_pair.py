"""Compare two belief traces of the same flights (scripts/diag_belief.py, two estimators or two policies): for the
flights each one loses against the other, how the flight started and when the estimator put its list index right.

    python scripts/diag_pair.py A.npz B.npz --names "published estimator" v6 --out pair.json

For each direction (the flights A completes and B does not, and the reverse) and for each trace on those flights:

  wrong_at_start      flights whose shown next gate is not the true one in the first 0.1 s
  right_again_s       of those, when the shown next gate is the true one again (quartiles, while the flight lasts)
  never_right         of those, flights that end before it is
  end_s               when the flights end (quartiles; 30 s = the time limit)
  pass1_s, pass2_s    median time of the first and second true gate pass; n_pass2: flights with a second pass
  start               counts of "true next gate -> shown next gate" at 0.04 s, for the flights that start wrong
                      (gates numbered from G1, as on the failure sheets)
  one_gate_at_start   flights with one detected gate at 0.04 s; one_gate_start_at: their true next gate
  first_change_s      median time of the estimator's first relock or next-gate jump
  in_view             mean number of detected gates per frame in each half second of the first 3 s, while the flight lasts
                      (also for all flights of each trace, at the top level)

Times are steps of 0.02 s. Three laps = 18 gates, as in scripts/eval_est.py.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

DT = 0.02
START = 5  # steps: "at the start"
PROBE = 2  # step at which start labels are read


def _q(v: np.ndarray) -> list[float] | None:
    return [round(float(x), 2) for x in np.percentile(v, [25, 50, 75])] if v.size else None


def _first(m: np.ndarray) -> int:
    i = np.flatnonzero(m)
    return int(i[0]) if i.size else -1


def stats(z, idx: np.ndarray) -> dict:
    wrong, alive, passed = z["wrong"][:, idx], z["alive"][:, idx], z["passed"][:, idx]
    end = alive.sum(0)
    w0 = wrong[:START].any(0)
    right = []
    for j in np.flatnonzero(w0):
        r = _first(~wrong[START : end[j], j])
        right.append(r + START if r >= 0 else -1)
    right = np.array(right, dtype=int)
    p = [np.flatnonzero(passed[:, j]) for j in range(len(idx))]
    p1 = np.array([x[0] for x in p if x.size >= 1])
    p2 = np.array([x[1] for x in p if x.size >= 2])
    start = collections.Counter(f"G{z['target'][PROBE, e] + 1}->G{z['est_nxt'][PROBE, e] + 1}" for e in idx[w0])
    one = z["ndet"][PROBE, idx] == 1
    one_at = collections.Counter(f"G{z['target'][PROBE, e] + 1}" for e in idx[one])
    change = np.array([_first(z["u_relock"][:, e] | z["u_geo_jump"][:, e]) for e in idx])
    return dict(
        wrong_at_start=int(w0.sum()), right_again_s=_q(right[right >= 0] * DT), never_right=int((right < 0).sum()),
        end_s=_q(end * DT), pass1_s=round(float(np.median(p1)) * DT, 2) if p1.size else None,
        pass2_s=round(float(np.median(p2)) * DT, 2) if p2.size else None, n_pass2=int(p2.size),
        start=dict(start.most_common()), one_gate_at_start=int(one.sum()), one_gate_start_at=dict(one_at.most_common()),
        first_change_s=round(float(np.median(change[change >= 0])) * DT, 2) if (change >= 0).any() else None,
        in_view=in_view(z, idx),
    )  # fmt: skip


def in_view(z, idx: np.ndarray, window: int = 25, steps: int = 150) -> list[float | None]:
    nd, al = z["ndet"][:steps, idx].astype(np.float32), z["alive"][:steps, idx]
    out = []
    for s in range(0, steps, window):
        n = al[s : s + window].sum()
        out.append(round(float((nd[s : s + window] * al[s : s + window]).sum() / n), 2) if n else None)
    return out


def direction(z_win, z_lose, names, layouts, per_layout) -> dict:
    g_win, g_lose = z_win["passed"].sum(0), z_lose["passed"].sum(0)
    idx = np.flatnonzero((g_win >= 18) & (g_lose < 18))
    out = dict(n=int(idx.size), lost_by=names[1], completed_by=names[0])
    if layouts:
        fidx = z_lose["flight_idx"][idx]
        out["by_layout"] = dict(collections.Counter(layouts[int(f) // per_layout] for f in fidx).most_common())
    out[names[1]] = stats(z_lose, idx)
    out[names[0]] = stats(z_win, idx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["a", "b"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    za, zb = np.load(args.a, allow_pickle=False), np.load(args.b, allow_pickle=False)
    if not np.array_equal(za["gates_pos"], zb["gates_pos"]):
        raise SystemExit(f"{args.a} and {args.b} hold different flights")
    sa = json.loads(str(za["summary"]))
    layouts, per = sa.get("layouts"), sa.get("episodes")
    na, nb = args.names
    res = dict(
        a=args.a, b=args.b, names=[na, nb], flights=int(za["alive"].shape[1]),
        three_laps={na: int((za["passed"].sum(0) >= 18).sum()), nb: int((zb["passed"].sum(0) >= 18).sum())},
        wrong_at_start={na: int(za["wrong"][:START].any(0).sum()), nb: int(zb["wrong"][:START].any(0).sum())},
        in_view={na: in_view(za, np.arange(za["alive"].shape[1])), nb: in_view(zb, np.arange(zb["alive"].shape[1]))},
        lost_by_b=direction(za, zb, (na, nb), layouts, per), lost_by_a=direction(zb, za, (nb, na), layouts, per),
    )  # fmt: skip
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("flights", "three_laps", "wrong_at_start")}), "->", args.out)


if __name__ == "__main__":
    main()

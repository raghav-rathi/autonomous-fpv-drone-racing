"""Flight-by-flight comparison of two evaluations over the same episodes.

    python3 scripts/compare_runs.py A.json B.json [--label-a published --label-b v6] [--json out.json]

Accepts the per-condition files of `scripts/eval_est.py` (stage 4: ``random`` + ``scenarios`` blocks with
``per_flight``), those of `scripts/acro_est.py` (one acrobatic track per file), the ``pooled.json`` of
`scripts/pool_stage5.py` (stage 5: blocks with ``flights_list``) and the per-block files of
`scripts/stage6_unreal.py fly` (Unreal: one block per file).
Per block: three-lap rate of each run with a 95 % Wilson interval, the flights that changed (lost by A and
completed by B, and the reverse), and the exact two-sided McNemar p-value for "the two runs complete the same
flights equally often". Crash rates likewise.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def wilson(k, n, z=1.959964):
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def blocks(path):
    d = json.loads(Path(path).read_text())
    out = {}
    if "random" in d and "per_flight" in d.get("random", {}):  # eval_est.py
        src = {"random": d["random"], **d.get("scenarios", {})}
        for name, b in src.items():
            pf = b["per_flight"]
            out[name] = dict(gates=pf["gates"], outcome=pf["outcome"], lap=b["lap_time_s"]["flying_mean"],
                             pose_wrong=b["perception"]["next_pose_wrong_step_frac"])  # fmt: skip
    elif d.get("mode") == "fly_unreal":  # stage6_unreal.py fly: one block per file
        pf = d["per_flight"]
        out[d["block"]] = dict(gates=pf["gates"], outcome=pf["outcome"], lap=d["lap_time_s"]["flying_mean"],
                               pose_wrong=d["perception"]["next_pose_wrong_step_frac"], ids=d["idx"])  # fmt: skip
    elif "standard" in d and "per_flight" in d:  # acro_est.py: one acrobatic track per file
        pf = d["per_flight"]
        out[d["track"]] = dict(gates=pf["gates"], outcome=pf["outcome"], lap=d["standard"]["lap_time_s"]["flying_mean"],
                               pose_wrong=d["perception"]["all"]["next_pose_wrong"])  # fmt: skip
    else:  # pool_stage5.py
        for name, b in d.items():
            fl = sorted(b["flights_list"], key=lambda f: f["flight"])
            out[name] = dict(gates=[f["gates"] for f in fl], outcome=[f["outcome"] for f in fl], lap=b["lap_time_s"],
                             pose_wrong=b["pose_wrong_step_frac"], ids=[f["flight"] for f in fl])  # fmt: skip
    return out


def compare(a, b):
    res = {}
    for name in a:
        if name not in b:
            continue
        ga, gb, oa, ob = a[name]["gates"], b[name]["gates"], a[name]["outcome"], b[name]["outcome"]
        if "ids" in a[name] and a[name]["ids"] != b[name].get("ids"):  # stage 5: keep the flights both runs have
            common = sorted(set(a[name]["ids"]) & set(b[name]["ids"]))
            ia = {f: i for i, f in enumerate(a[name]["ids"])}
            ib = {f: i for i, f in enumerate(b[name]["ids"])}
            ga, oa = [ga[ia[f]] for f in common], [oa[ia[f]] for f in common]
            gb, ob = [gb[ib[f]] for f in common], [ob[ib[f]] for f in common]
        n = min(len(ga), len(gb))
        sa, sb = [g >= 18 for g in ga[:n]], [g >= 18 for g in gb[:n]]
        ca, cb = [o > 0 for o in oa[:n]], [o > 0 for o in ob[:n]]
        gained = sum((not x) and y for x, y in zip(sa, sb))
        lost = sum(x and (not y) for x, y in zip(sa, sb))
        res[name] = dict(
            flights=n, a_3laps=sum(sa) / n, b_3laps=sum(sb) / n, a_ci=wilson(sum(sa), n), b_ci=wilson(sum(sb), n),
            gained=gained, lost=lost, p_mcnemar=mcnemar_exact(gained, lost), a_crash=sum(ca) / n, b_crash=sum(cb) / n,
            a_lap=a[name]["lap"], b_lap=b[name]["lap"], a_pose_wrong=a[name]["pose_wrong"], b_pose_wrong=b[name]["pose_wrong"],
            a_nocrash_fail=sum((not s) and (not c) for s, c in zip(sa, ca)) / n,
            b_nocrash_fail=sum((not s) and (not c) for s, c in zip(sb, cb)) / n,
        )  # fmt: skip
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = compare(blocks(args.a), blocks(args.b))
    la, lb = args.label_a, args.label_b
    print(f"{'block':>15} {'n':>5} | {la + ' 3 laps':>22} | {lb + ' 3 laps':>22} | {'gained/lost':>11} {'p':>9} | "
          f"crash {la[:6]:>6} {lb[:6]:>6} | pose-wrong {la[:6]:>6} {lb[:6]:>6}")
    for name, r in res.items():
        print(f"{name:>15} {r['flights']:>5} | {100 * r['a_3laps']:>6.1f}% [{100 * r['a_ci'][0]:.1f}, {100 * r['a_ci'][1]:.1f}] | "
              f"{100 * r['b_3laps']:>6.1f}% [{100 * r['b_ci'][0]:.1f}, {100 * r['b_ci'][1]:.1f}] | "
              f"{'+' + str(r['gained']) + ' / -' + str(r['lost']):>11} {r['p_mcnemar']:>9.2g} | "
              f"      {100 * r['a_crash']:>5.1f}% {100 * r['b_crash']:>5.1f}% |            {100 * r['a_pose_wrong']:>5.2f}% {100 * r['b_pose_wrong']:>5.2f}%")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(a=args.a, b=args.b, label_a=la, label_b=lb, blocks=res), indent=1))


if __name__ == "__main__":
    main()

"""Time series from the kinematic bench for the report: what the published estimator (v5) and v6 show the pilot
over the first seconds of a flight, and what they show a pilot that waits in front of a gate.

    cd fpv-racing && ../fpv-improvements/.venv-test/bin/python ../fpv-improvements/tests/bench_series.py

Writes fpv-improvements/report/data/bench_series.json.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tests")
import kinematic as K  # noqa: E402
from fpv import track  # noqa: E402
from fpv.perception.estimator import PRESETS, EstConfig  # noqa: E402

V5 = EstConfig(place_mem_w=0.3, rescue_after_next=False)
V6 = dataclasses.replace(V5, **PRESETS["v6"])
layouts = list(track.SCENARIOS)
flights = [f for name in layouts for f in K.layout_flights(name, jitter=True, seed=11, repeats=8)] + K.random_flights(192, seed=5)
group = np.array([f["layout"] for f in flights])
# starts drawn like the environment's spawns (1-2 m before the gate, +-0.3 m off its axis, +-0.4 rad of yaw), held still
starts = [f for name in layouts for f in K.layout_flights(name, n_gates=2, jitter=True, seed=31, repeats=16, spawn=True)]
waiting = K.hovering(starts, 4.0)
w_layout, w_start = np.array([f["layout"] for f in waiting]), np.array([f["start"] for f in waiting])

out = dict(dt=K.DT, flights=len(flights), waiting=len(waiting), layouts=layouts, configs={})
for name, cfg in (("v5", V5), ("v6", V6)):
    r = K.fly(cfg, flights, pitch=np.radians(10.0), noise_px=0.15, miss_p=0.02, seed=3)
    pw, tilt = r["pose_wrong"], r["tilt_err"]
    series = dict(
        pose_wrong=pw.mean(1).round(4).tolist(), idx_wrong=r["wrong"].mean(1).round(4).tolist(),
        tilt_mean=tilt.mean(1).round(3).tolist(), tilt_p90=np.percentile(tilt, 90, axis=1).round(3).tolist(),
        pose_wrong_by_layout={g: pw[:, group == g].mean(1).round(4).tolist() for g in layouts + ["random"]},
        height_err_p90=np.percentile(np.abs(r["err"][..., 2]), 90, axis=1).round(3).tolist(),
        after_next_off=(r["after_next_err"] > 1.0).mean(1).round(4).tolist(),
        flipped=(r["yaw_err"] > np.pi / 2).mean(1).round(4).tolist(),
    )  # fmt: skip
    flying = dict(pose_wrong=float(pw.mean()), idx_wrong=float(r["wrong"].mean()), after_next_off=float((r["after_next_err"] > 1.0).mean()),
                  flipped=float((r["yaw_err"] > np.pi / 2).mean()), untracked=float((~r["own_next"]).mean()),
                  relocks_per_flight=float(r["relock"].sum() / len(flights)))  # fmt: skip
    h = K.fly(cfg, waiting, pitch=0.0, noise_px=0.15, miss_p=0.02, seed=2)
    a2 = h["after_next_err"] > 1.0
    # the first look (0.5 s, before v6 first moves on to another labelling) and what never comes right in 4 s
    end = dict(untracked=~h["own_next"][25], flipped=h["yaw_err"][25] > np.pi / 2, pose_wrong=h["pose_wrong"][25],
               after_next_off=a2[25], idx_wrong=h["wrong"][25], untracked_stuck=(~h["own_next"][10:]).all(0),
               after_next_stuck=a2[10:].all(0))  # fmt: skip
    table = {lay: {f"G{g + 1}": {k: int(v[(w_layout == lay) & (w_start == g)].sum()) for k, v in end.items()} for g in range(6)}
             for lay in layouts}  # fmt: skip
    labels = float(np.mean([len(set(h["est_nxt"][10:, e].tolist())) for e in range(len(waiting))]))
    out["configs"][name] = dict(series=series, flying=flying,
                                waiting=dict(per_gate=16, table=table, total={k: float(v.mean()) for k, v in end.items()},
                                             labels_offered=labels))  # fmt: skip
    print(name, "flying:", {k: round(v, 4) for k, v in flying.items()}, "tilt after 0.1 s", round(float(tilt[5].mean()), 2),
          "waiting:", {k: round(float(v.mean()), 4) for k, v in end.items()}, "labels offered", round(labels, 2), flush=True)


def spell_frac(mask, n=15):
    """Share of flights in which ``mask`` [T, N] holds for n consecutive steps (0.3 s) somewhere."""
    c = np.cumsum(np.concatenate([np.zeros((1, mask.shape[1])), mask], 0), 0)
    return float(((c[n:] - c[:-n]) >= n).any(0).mean())


# the same flights with worse detections: corner noise [px] and share of missed detections
out["noise"] = []
for px, miss in ((0.15, 0.02), (0.4, 0.08), (0.8, 0.15)):
    row = dict(px=px, miss=miss)
    for name, cfg in (("v5", V5), ("v6", V6)):
        r = K.fly(cfg, flights, pitch=np.radians(10.0), noise_px=px, miss_p=miss, seed=3)
        row[name] = dict(pose_wrong=float(r["pose_wrong"].mean()), spell_frac=spell_frac(r["pose_wrong"]),
                         idx_wrong=float(r["wrong"].mean()), relocks_per_flight=float(r["relock"].sum() / len(flights)))  # fmt: skip
    out["noise"].append(row)
    print("noise", px, miss, {k: {m: round(v, 4) for m, v in row[k].items()} for k in ("v5", "v6")}, flush=True)
dst = Path(__file__).resolve().parents[1] / "report" / "data" / "bench_series.json"
dst.write_text(json.dumps(out))
print("wrote", dst)

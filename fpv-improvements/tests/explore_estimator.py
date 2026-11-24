"""Compare estimator configurations on kinematic flights (tests/kinematic.py of the project). CPU, a few minutes.

    cd fpv-racing && ../fpv-improvements/.venv-test/bin/python ../fpv-improvements/tests/explore_estimator.py [mode] [filter]

mode: cumulative (default; v5, then one fix added at a time) or ablation (v6, then v6 without one fix at a time).
Flights: the six named layouts, every start gate, 8 gate-shift draws each (288), and 192 generated tracks; the
kinematic drone flies 8 gates at 4 m/s, 10 deg nose down. Two detection settings: exact corners, and 0.15 px
corner noise with 2 % misses. Printed per configuration: share of steps with a wrong list index, share of steps
with the shown next gate in the wrong place, flights with such a spell of 0.3 s or more, relocks per flight.
"""

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "tests")
import kinematic as K  # noqa: E402

from fpv import track  # noqa: E402
from fpv.perception.estimator import PRESETS, EstConfig  # noqa: E402

V5 = EstConfig(place_mem_w=0.3, rescue_after_next=False)  # the estimator config of the published policy
FIXES = dict(
    range=dict(size_range="angular"), tilt=dict(tilt_fast=True, tilt_full_frames=20), fit=dict(fit_weight=0.3),
    seen=dict(next_seen_weight=0.3), anchors=dict(anchor_range=8.0), entry=dict(entry_weight=0.4),
    evidence=dict(reloc_evidence=10.0), direction=dict(pass_dir=True), rigid=dict(scur_rigid=True),
    stall=dict(stall_steps=30),
)
assert {k: v for f in FIXES.values() for k, v in f.items()} == PRESETS["v6"], "FIXES and the v6 preset differ"
V6 = dataclasses.replace(V5, **{k: v for f in FIXES.values() for k, v in f.items()})


def configs(mode):
    if mode == "ablation":
        out = {"v6 (all fixes)": V6}
        for name, f in FIXES.items():
            out[f"v6 without {name}"] = dataclasses.replace(V6, **{k: getattr(V5, k) for k in f})
        return out
    out, cfg = {"v5 (published)": V5}, V5
    for name, f in FIXES.items():
        cfg = dataclasses.replace(cfg, **f)
        out[f"+ {name}"] = cfg
    return out


def long_spells(mask, n=15):
    """Per flight: does ``mask`` [T, N] hold for n consecutive steps somewhere?"""
    c = np.cumsum(np.concatenate([np.zeros((1, mask.shape[1])), mask], 0), 0)
    return ((c[n:] - c[:-n]) >= n).any(0)


mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("cumulative", "ablation") else "cumulative"
only = [a for a in sys.argv[1:] if a not in ("cumulative", "ablation")]
layouts = list(track.SCENARIOS)
named = [f for name in layouts for f in K.layout_flights(name, jitter=True, seed=11, repeats=8)]
rand = K.random_flights(192, seed=5)
flights = named + rand
# the same starts with the drone held still for 4 s: what a pilot that waits is shown
waiting = K.hovering([f for name in layouts for f in K.layout_flights(name, n_gates=2, jitter=True, seed=31, repeats=8)]
                     + K.random_flights(96, seed=9, n_gates=2), 4.0)  # fmt: skip
groups = {name: np.array([f["layout"] == name for f in flights]) for name in layouts + ["random"]}
print(f"{len(flights)} flights ({len(named)} on named layouts, {len(rand)} on generated tracks), "
      f"{min(len(f['pos']) for f in flights)} steps each, mode {mode}")
results = {}
for cname, cfg in configs(mode).items():
    if only and not any(o in cname for o in only):
        continue
    t0 = time.time()
    h = K.fly(cfg, waiting, pitch=0.0, noise_px=0.15, miss_p=0.02, seed=2)
    hover = dict(untracked_1s=float((~h["own_next"][50]).mean()), untracked_4s=float((~h["own_next"][-1]).mean()),
                 pose_wrong_4s=float(h["pose_wrong"][-1].mean()), after_next_off_4s=float((h["after_next_err"][-1] > 1.0).mean()))  # fmt: skip
    results[f"{cname} | waiting"] = hover
    print(f"{cname:>22} waiting 4 s before a gate ({len(waiting)} starts): next gate untracked after 1 s {100 * hover['untracked_1s']:.1f}%, "
          f"after 4 s {100 * hover['untracked_4s']:.1f}%; shown in the wrong place after 4 s {100 * hover['pose_wrong_4s']:.1f}%; "
          f"gate after next over 1 m off {100 * hover['after_next_off_4s']:.1f}%  ({time.time() - t0:.0f} s)", flush=True)
    for dname, kw in (("exact", {}), ("noisy", dict(noise_px=0.15, miss_p=0.02))):
        t0 = time.time()
        r = K.fly(cfg, flights, pitch=np.radians(10.0), seed=3, **kw)
        spell = long_spells(r["pose_wrong"])
        row = dict(idx_wrong=float(r["wrong"].mean()), pose_wrong=float(r["pose_wrong"].mean()),
                   spell_frac=float(spell.mean()), relocks_per_flight=float(r["relock"].sum() / len(flights)),
                   never_locked=float((~r["locked"].any(0)).mean()),
                   by_layout={g: dict(pose_wrong=float(r["pose_wrong"][:, m].mean()), spell_frac=float(spell[m].mean()),
                                      idx_wrong_at_start=float(r["wrong"][0, m].mean())) for g, m in groups.items()})  # fmt: skip
        results[f"{cname} | {dname}"] = row
        per = " ".join(f"{g[:6]}:{100 * v['spell_frac']:4.0f}%" for g, v in row["by_layout"].items())
        print(f"{cname:>22} {dname:>6}: idx-wrong {100 * row['idx_wrong']:5.1f}%  pose-wrong {100 * row['pose_wrong']:5.2f}%  "
              f"flights with a 0.3 s spell {100 * row['spell_frac']:5.1f}%  relocks/flight {row['relocks_per_flight']:.2f}   "
              f"[{per}]  ({time.time() - t0:.0f} s)", flush=True)
out = Path(__file__).resolve().parent / f"explore_{mode}.json"
out.write_text(json.dumps(results, indent=1))
print("wrote", out)

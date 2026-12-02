"""The comparison page: the published work and this work side by side, mostly in pictures.

Built by `build.py --page compare` from the same result files, style sheet and charts as the full report
(content.py). Grey is always the published repository at commit 1e63a62, magenta this work.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path

import sec_c
import svg
from common import BLOCKS, NAMES, PUBLISHED, callout, chip, ci, fig, pct, pending, table, test_count
from sec_b import FIX_LABEL, FIX_ORDER

TITLE_PLAIN = "The published FPV racing pipeline and v6, side by side"
REPO = Path(__file__).resolve().parents[2]  # the repository root
BASE = "1e63a62"  # the published commit this work starts from
FULL = "fpv-racing-report.html"  # the full report, built into the same folder

# fix: (name, what the published estimator did, what v6 does)
FIX_TEXT = {
    "range": ("Range from angles", "The range of a far gate came from its longest edge in pixels. That reads a gate near the image border too near.",
              "The range comes from the angle between the rays through two corners."),
    "tilt": ("Tilt in the first frames", "The estimator started level and corrected its tilt with a gain of 0.05 per frame.",
             "The first 20 tilt measurements take the whole up vector of a near gate and are averaged in directly."),
    "fit": ("Fit tie-break", "Among matchings that explained the same detections, the first in the list won.",
            "The matching that fits the detections closest wins."),
    "seen": ("Seen-next prior", "The gate shown as next could be one that is only predicted from the course list.",
             "A matching whose next gate the camera sees is preferred."),
    "anchors": ("Far anchors", "Only a gate nearer than 3.55 m could start a matching.",
                "Gates up to 8 m away can, and the mirrored heading is tried as well."),
    "entry": ("Entry-side prior", "A near gate could be matched turned round, which is how the figure-8 was taken for its half-turn twin.",
              "A near gate seen from its exit side costs the matching 0.4."),
    "evidence": ("Evidence relock", "A better matching had to win ten frames in a row before the belief changed.",
                 "Strong evidence changes the belief sooner."),
    "direction": ("Pass direction", "A gate's direction of travel stayed unknown after the drone had flown through it.",
                  "The direction is remembered, and a matching that reverses it is penalised."),
    "rigid": ("Rigid scoring", "The belief was scored on its own tracked gates, which follow the detections whatever their labels.",
              "The belief is scored on a rigid fit of the course list, as its rivals are."),
    "stall": ("Standstill rule", "When the drone held still nothing changed the belief, and the flight ran out its 30 seconds.",
              "After 0.6 s at a standstill the estimator offers a matching it has not tried."),
}  # fmt: skip


def s4(D, cond: str = "x1") -> dict:
    """Published estimator against v6 at the noise-model level, by track set, in the report's order."""
    return sec_c.ordered(sec_c.paired(D, f"results/exp/stage4/base/eval_{cond}.json", f"results/exp/stage4/v6/eval_{cond}.json"))


def mean_fail(D, run: str, cond: str = "x1") -> float:
    return sec_c.mean_fail(D.get(f"results/exp/{run}/eval_{cond}.json"))


def per_thousand(res: dict) -> tuple[int, int, int, int]:
    """Of 1,000 flights pooled over the blocks of a paired comparison: (fail on both estimators, completed by the
    published one only, completed by v6 only, completed by both), rounded so that the four add up to 1,000."""
    n = sum(r["flights"] for r in res.values())
    won, lost = sum(r["gained"] for r in res.values()), sum(r["lost"] for r in res.values())
    both = sum(round((1 - r["a_3laps"]) * r["flights"]) for r in res.values()) - won
    exact = [1000 * v / n for v in (both, lost, won, n - both - lost - won)]
    out = [int(v) for v in exact]
    for i in sorted(range(4), key=lambda i: exact[i] - out[i], reverse=True)[: 1000 - sum(out)]:
        out[i] += 1
    return tuple(out)


def pair_row(label: str, r: dict, ref: float | None = None, ref_tip: str = "") -> dict:
    return dict(label=label, a=(100 * r["a_3laps"], 100 * r["a_ci"][0], 100 * r["a_ci"][1]),
                b=(100 * r["b_3laps"], 100 * r["b_ci"][0], 100 * r["b_ci"][1]), note=sec_c.p_text(r["p_mcnemar"]),
                sig=r["p_mcnemar"] < 0.05, ref=ref, ref_tip=ref_tip)  # fmt: skip


def levels_data(D) -> dict:
    """Every paired comparison of the page: noise model by track, split-S, synthetic renderer, Unreal."""
    s5 = sec_c.ordered(sec_c.paired(D, "results/exp/stage5/base/pooled.json", "results/exp/stage5/v6/pooled.json"))
    return dict(
        noise=s4(D),
        acro=sec_c.paired(D, "results/exp/acro/base/acro_est_x1.json", "results/exp/acro/v6/acro_est_x1.json")["split_s"],
        synth=s5["random"],
        synth_named={n: r for n, r in s5.items() if n != "random"},
        unreal=sec_c.unreal_paired(D),
        unreal_split=sec_c.unreal_paired(D, tracks=("split_s",))["split_s"],
    )  # fmt: skip


def hero(D) -> str:
    L = levels_data(D)
    both, lost, won, ok = per_thousand(L["noise"])
    # the same dot is the same flight in both panels: the first block fails on the published estimator
    left = svg.waffle([(both + won, "fail"), (1000 - both - won, "ok")], label=f"{both + won} of 1,000 flights fail on the published estimator")
    right = svg.waffle([(both, "fail"), (won, "won"), (lost, "lost"), (ok, "ok")], label=f"{both + lost} of 1,000 flights fail on v6")
    n = sum(r["flights"] for r in L["noise"].values())
    ue = L["unreal"]
    ue_n = sum(r["flights"] for r in ue.values())
    ue_a, ue_b = sum(sec_c.n3(r, "a") for r in ue.values()), sum(sec_c.n3(r, "b") for r in ue.values())
    sp, sy = L["unreal_split"], L["synth"]
    stats = [
        dict(k="Flights without three laps, noise model", a=f"{mean_fail(D, 'stage4/base'):.1f}%", b=f"{mean_fail(D, 'stage4/v6'):.1f}%",
             d=f"{n:,} flights on seven track sets, the same flights for both."),
        dict(k="Three laps, real detector, rendered frames", a=pct(sy["a_3laps"]), b=pct(sy["b_3laps"]),
             d=f"{sy['flights']:,} unseen random tracks. The README has {PUBLISHED['pipeline']['synth_random']['three_laps']}% on 2,048."),
        dict(k="Three laps in Unreal, flat tracks", a=f"{ue_a} of {ue_n}", b=f"{ue_b} of {ue_n}",
             d=" and ".join(NAMES[t] if i == 0 else NAMES[t].lower() for i, t in enumerate(ue)) + ", real detector."),
        dict(k="Three laps in Unreal, split-S", a=f"{sec_c.n3(sp, 'a')} of {sp['flights']}", b=f"{sec_c.n3(sp, 'b')} of {sp['flights']}",
             d="The acrobatic track, with its own policy. "
               + (f"v6 wins {sp['gained']} flights and loses {sp['lost']}." if sp["p_mcnemar"] < 0.05 else
                  "No gain here." if sp["gained"] + sp["lost"] <= 2 else f"No clear difference, {sp['gained']} flights won and {sp['lost']} lost.")),
    ]  # fmt: skip
    cards = "".join(f'<div class="stat"><p class="k">{s["k"]}</p><p class="v"><span class="from">{s["a"]}</span>{s["b"]}</p>'
                    f'<p class="d">{s["d"]}</p></div>' for s in stats)  # fmt: skip
    return f"""<header class="hero"><div class="hero-inner">
<div><p class="eyebrow">Before and after</p><h1>The published pipeline and v6, <em>on the same flights</em></h1>
<p class="lead">This page sets the repository you gave me next to what I did with it. Grey is the published work at
commit 1e63a62 and magenta is this work. Each pair of numbers comes from the same flights, flown once on the published
state estimator and once on the changed one, v6.</p>
<ul class="meta"><li>published policy and detector, unchanged</li><li>estimator code only</li><li>one RTX 4090</li><li>simulation only</li></ul></div>
<div class="wf">
<div class="wfrow"><p class="wfk"><b>Published estimator</b><span>{both + won} of 1,000 flights do not finish three laps</span></p>{left}</div>
<div class="wfrow"><p class="wfk"><b>v6</b><span>{both + lost} of 1,000 flights do not finish three laps</span></p>{right}</div>
<p class="wflegend"><span><i class="wf-fail"></i>does not finish three laps</span><span><i class="wf-won"></i>failed before, finishes on v6</span>
<span><i class="wf-lost"></i>finished before, fails on v6</span></p>
<p class="viewcap">One dot is one flight in a thousand at the noise-model level, pooled over the seven track sets. A dot
is the same flight in both panels.</p>
</div>
</div></header>
<div class="stats">{cards}</div>"""


def glance(D) -> str:
    p = PUBLISHED["pipeline"]
    L = levels_data(D)
    n = sum(r["flights"] for r in L["noise"].values())
    return f"""
<p class="lede">The repository teaches a simulated quadrotor to race through gates from its camera. Its newest system is
a pipeline of a detector network, written code that turns detections into a state, and a flight policy. This work
changes only the written code.</p>
<div class="sides wide">
<div class="side"><p class="k">Before, commit 1e63a62</p><h3>The published work</h3>
<ul>
<li>A teacher that flies from exact state, camera students that copy it, and the perception pipeline.</li>
<li>Checkpoints for all of them on two model pages.</li>
<li>Pipeline results in the README: {p["unreal_slalom"][0]} of {p["unreal_slalom"][1]} slalom flights and
{p["unreal_split_s"][0]} of {p["unreal_split_s"][1]} split-S flights in Unreal, {p["synth_random"]["three_laps"]}% on
unseen random tracks, {p["synth_named"]["mean"]}% on the six named tracks.</li>
<li>Trained and measured on one node with six H100s.</li>
</ul></div>
<div class="side new"><p class="k">After, the commits on top of it</p><h3>This work</h3>
<ul>
<li>The repository rebuilt on one RTX 4090, and its published numbers checked.</li>
<li>The cause of the lost flights found in the written state estimator.</li>
<li>{len(FIX_ORDER)} fixes in the estimator, switched on by <code>--est v6</code> and off by default. The comparison uses the published networks.</li>
<li>Both estimators measured on the same {n:,} flights and at two levels with the real detector.</li>
{"<li>The policy retrained on v6 with the published recipe, as a separate test.</li>" if D.opt("results/exp/stage4/p6/eval_x1.json") else ""}
<li>{test_count()} tests, a flight-by-flight comparison tool, belief traces and pinned requirements.</li>
</ul></div>
</div>
{fig('''<div class="pipe">
<div class="box"><div class="k">Input</div><div class="t">Camera frame</div><div class="s">320 × 180 pixels, 50 times a second.</div></div>
<div class="box"><div class="k">CNN, unchanged</div><div class="t">Gate detector</div><div class="s">Four corners for each gate in view.</div></div>
<div class="box changed"><div class="k">Written code, changed</div><div class="t">Geometry</div><div class="s">Corners to range and heading.</div></div>
<div class="box changed"><div class="k">Written code, changed</div><div class="t">State estimator</div><div class="s">Which gate is next, speed and tilt.</div></div>
<div class="box"><div class="k">PPO, unchanged</div><div class="t">Flight policy</div><div class="s">Thrust and three body rates.</div></div>
</div>''', "<b>What changed.</b> The detector and the policy are the published checkpoints in every number on this page"
     + (" outside the section on a retrained policy" if D.opt("results/exp/stage4/p6/eval_x1.json") else "")
     + ". Only the two written parts between them differ.", wide=True)}
"""


def repro(D) -> str:
    pub = PUBLISHED
    rc, rt = D.get("results/repro/teacher_circuit.json"), D.get("results/repro/teacher_random.json")
    if not (rc and rt):
        return pending("results/repro/teacher_*.json")
    rows = []

    def add(label, blk, published):
        here = blk["randomised"]["lap_time_s"]["flying_mean"]
        rows.append(dict(label=label, a=(here, here, here), ref=published, ref_tip=f"{label}, README: {published:.2f} s",
                         right=(f"{here:.2f} s", f"README {published:.2f}")))  # fmt: skip

    add("Circuit teacher", rc, pub["circuit_teacher"]["lap"])
    for n in BLOCKS:
        add(f"Track teacher, {NAMES[n].lower()}", rt if n == "random" else rt["scenarios"][n], pub["teacher_tracks"][n][1])
    flights = rc["randomised"]["episodes"] + rt["randomised"]["episodes"] + sum(b["randomised"]["episodes"] for b in rt["scenarios"].values())
    done = (round(rc["randomised"]["frac_3_laps"] * rc["randomised"]["episodes"]) + round(rt["randomised"]["frac_3_laps"] * rt["randomised"]["episodes"])
            + sum(round(b["randomised"]["frac_3_laps"] * b["randomised"]["episodes"]) for b in rt["scenarios"].values()))  # fmt: skip
    chart = svg.dumbbell(rows, lo=4.0, hi=8.0, unit=" s", digits=2, names=("measured here", ""), ref_name="README",
                         label_w=230, row_h=36, label="Teacher lap times, README against this machine")  # fmt: skip
    L = levels_data(D)
    sy, named = L["synth"], L["synth_named"]
    slalom24 = sec_c.paired(D, "results/published/unreal_slalom_24_flights.json", "results/exp/unreal/base/slalom.json")["slalom"]
    split24 = sec_c.paired(D, "results/published/unreal_split_s_24_flights.json", "results/exp/unreal/base/split_s.json")["split_s"]

    def same(r):
        if r["gained"] + r["lost"]:
            return f"{r['gained'] + r['lost']} flights end differently"
        return "the same flight fails" if r["flights"] - sec_c.n3(r, "b") == 1 else "the same flights fail"

    prow = [
        ["Synthetic renderer, unseen random tracks", f"{pub['pipeline']['synth_random']['three_laps']}% of 2,048",
         f"{pct(sy['a_3laps'])} of {sy['flights']:,} <span class='sub'>95% interval {100 * sy['a_ci'][0]:.1f} to {100 * sy['a_ci'][1]:.1f}</span>",
         chip("consistent", "ok") if 100 * sy["a_ci"][0] <= pub["pipeline"]["synth_random"]["three_laps"] <= 100 * sy["a_ci"][1] else chip("differs", "warn")],
        ["Unreal, slalom", f"{pub['pipeline']['unreal_slalom'][0]} of {pub['pipeline']['unreal_slalom'][1]}",
         f"{sec_c.n3(slalom24, 'b')} of {slalom24['flights']} <span class='sub'>{same(slalom24)}</span>",
         chip("matches", "ok") if slalom24["gained"] + slalom24["lost"] == 0 else chip("differs", "warn")],
        ["Unreal, split-S", f"{pub['pipeline']['unreal_split_s'][0]} of {pub['pipeline']['unreal_split_s'][1]}",
         f"{sec_c.n3(split24, 'b')} of {split24['flights']} <span class='sub'>{same(split24)}</span>",
         chip("matches", "ok") if split24["gained"] + split24["lost"] == 0 else chip("differs", "warn")],
    ]  # fmt: skip
    if len(named) == 6:
        pm = pub["pipeline"]["synth_named"]
        k, n = sum(sec_c.n3(r, "a") for r in named.values()), sum(r["flights"] for r in named.values())
        v, lo, hi = ci(k, n)
        prow.insert(1, ["Synthetic renderer, six named tracks", f"{pm['mean']}% mean, {pm['n']:,} per track",
                        f"{v:.1f}% mean, {n // 6:,} per track <span class='sub'>95% interval {lo:.1f} to {hi:.1f}</span>",
                        chip("consistent", "ok") if lo <= pm["mean"] <= hi else chip("differs", "warn")])  # fmt: skip
    laps = (f"All {flights:,} teacher flights completed three laps, as published." if done == flights else
            f"{done:,} of {flights:,} teacher flights completed three laps.")  # fmt: skip
    return f"""
<p class="lede">I first reran the published work as it is, so that the comparison starts from a baseline I measured myself.</p>
{fig(chart, f"<b>Teacher lap times.</b> A diamond is the number in the README and a dot the lap time measured here. They coincide on every row. {laps}")}
{table(["Pipeline with the published estimator", "README", "Measured here", ""], prow, wrapfirst=True)}
<p>So the grey marks on this page stand for the published work, measured again on other hardware. I did not retrain the
camera students{"" if len(named) == 6 else ", and I did not rerun the six named tracks on the synthetic renderer"}.</p>
"""


def same_flight(D) -> str:
    out = []
    for flight in (17, 0):
        rel = f"results/exp/video/slalom_{flight}"
        info = D.get(rel + ".json")
        if not info:
            continue
        a, b = info["runs"]
        out.append(fig(D.video(rel + ".mp4", f"Slalom flight {flight} in Unreal on both estimators", rel + ".jpg"),
                       f"<b>Slalom flight {flight} in Unreal, published estimator on the left and v6 on the right.</b> The top row is "
                       f"the pilot's view, the frame the detector gets. The bottom row is a chase view with the true next gate in "
                       f"green. On the published estimator the drone {sec_c.ue_story(a)}. On v6 it {sec_c.ue_story(b)}. The first "
                       f"{info['seconds']:.0f} seconds are shown.", wide=True))  # fmt: skip
    for key, name in (("figure8", "figure-8"), ("slalom", "slalom")):
        rp = D.get(f"results/exp/replay/replay_{key}_x1.json")
        if not rp:
            continue
        a, b = rp["panels"]
        end = f"{a['outcome']} after {a['seconds']:.1f} s and {a['gates']} gates" if a["crashed"] else f"passes {a['gates']} gates in 30 s"
        out.append(fig(svg.replay(rp, f"replay-{key}"),
                       f"<b>One {name} flight at the noise-model level, top view.</b> Press Play or drag the slider. The black dot is "
                       f"the drone, the green gate the true next gate, and the square where the estimator shows the next gate. The "
                       f"trail turns red while the square is in the wrong place. On the published estimator the drone {end}. On v6 it "
                       f"passes {b['gates']} gates in its 30 seconds. The first {b['seconds']:.0f} seconds are shown.", wide=True))  # fmt: skip
    return ('<p class="lede">The quickest way to see the difference is one flight flown twice, with the same start, the same '
            "track and the same random seed.</p>" + "".join(out))


def levels(D) -> str:
    L = levels_data(D)
    pub = PUBLISHED["pipeline"]
    rows = [dict(head="Detector noise model, 2,048 flights per row")]
    rows += [pair_row(NAMES[n], r) for n, r in L["noise"].items()]
    rows.append(pair_row("Split-S, own policy", L["acro"]))
    rows.append(dict(head="Real detector on rendered frames"))
    rows.append(pair_row(f"Random tracks, {L['synth']['flights']:,} flights", L["synth"], pub["synth_random"]["three_laps"],
                         f"README: {pub['synth_random']['three_laps']}% of 2,048 flights"))  # fmt: skip
    rows += [pair_row(f"{NAMES[n]}, {r['flights']:,} flights", r) for n, r in L["synth_named"].items()]
    rows.append(dict(head="Real detector in Unreal"))
    for t, r in L["unreal"].items():
        ref = 100 * pub["unreal_slalom"][0] / pub["unreal_slalom"][1] if t == "slalom" else None
        rows.append(pair_row(f"{NAMES[t]}, {r['flights']} flights", r, ref,
                             f"README: {pub['unreal_slalom'][0]} of {pub['unreal_slalom'][1]}, the first 24 of these flights"))  # fmt: skip
    sp = L["unreal_split"]
    rows.append(pair_row(f"Split-S, {sp['flights']} flights", sp, 100 * pub["unreal_split_s"][0] / pub["unreal_split_s"][1],
                         f"README: {pub['unreal_split_s'][0]} of {pub['unreal_split_s'][1]}"
                         + (", the first 24 of these flights" if sp["flights"] > 24 else "")))  # fmt: skip
    overview = svg.dumbbell(rows, lo=60, hi=100, label_w=200, row_h=36, ref_name="README, where it has the number",
                            label="Three-lap rate at every level of test, published estimator against v6")  # fmt: skip
    ends = []
    for n, r in L["noise"].items():
        for side, who in (("a", "published"), ("b", "v6")):
            stall = 100 * r[f"{side}_nocrash_fail"]
            ends.append(dict(label=f"{NAMES[n]}, {who}" if side == "a" else "v6", name=f"{NAMES[n]}, {who}",
                             crash=max(100 * (1 - r[f"{side}_3laps"]) - stall, 0.0), stall=stall))  # fmt: skip
    ends_fig = svg.stacked(ends, [("crash", "bar-bad", "crashes before three laps"), ("stall", "bar-warn", "stalls for its 30 seconds")],
                           label="Flights that do not finish three laps, by how they end", label_w=250, row_h=24, unit="%")  # fmt: skip
    div = svg.diverging([dict(label=NAMES[n], won=r["gained"], lost=r["lost"], note=sec_c.p_text(r["p_mcnemar"])) for n, r in L["noise"].items()]
                        + [dict(label="Split-S, own policy", won=L["acro"]["gained"], lost=L["acro"]["lost"], note=sec_c.p_text(L["acro"]["p_mcnemar"]))],
                        label="Flights won and lost by v6 per track", label_w=190)  # fmt: skip
    won, lost = sum(r["gained"] for r in L["noise"].values()), sum(r["lost"] for r in L["noise"].values())
    stalls = [sum(round(r[f"{s}_nocrash_fail"] * r["flights"]) for r in L["noise"].values()) for s in ("a", "b")]
    n = sum(r["flights"] for r in L["noise"].values())
    laps = [r["b_lap"] - r["a_lap"] for r in L["noise"].values()]
    lat = [D.opt(f"results/exp/latency/bench_{k}.json") for k in ("base", "v6")]
    speed = ""
    if all(lat) and max(laps) <= 0.005:
        a, b = (x["batch_1"]["onboard_det_est_policy_ms"]["median"] for x in lat)
        speed = (f"<p>Nothing was traded for it in speed. The mean lap time is equal or shorter on every track set, by up to "
                 f"{-min(laps):.2f} s. Detector, estimator and policy together take {b:.2f} ms per frame with v6 and {a:.2f} ms with "
                 f"the published estimator on the RTX 4090.</p>")  # fmt: skip
    return f"""
<p class="lede">The project can be tested at three levels. The noise model renders nothing and is fast, so it carries the
statistics. The other two put the real detector in the loop, first on the project's own renderer and then in Unreal.</p>
{fig(overview, "<b>Three laps completed, published estimator against v6, with 95% intervals.</b> Each row is one set of flights flown on both. A diamond marks the number the README gives for that test. The p-value is an exact McNemar test on the flights that changed.")}
<h3>How the lost flights end</h3>
{fig(ends_fig, f"<b>Flights that do not finish three laps at the noise-model level,</b> as a share of 2,048 per track set. A stall is a flight that neither crashes nor finishes. The published estimator stalls on {stalls[0]} of the {n:,} flights and v6 on {stalls[1]}.")}
<h3>Flights that changed</h3>
{fig(div, f"<b>The same comparison flight by flight.</b> Won is a flight the published estimator lost and v6 completes. Lost is the reverse. Over the seven six-gate track sets v6 wins {won:,} flights and loses {lost}.")}
{speed}
"""


def inside(D) -> str:
    trows = []
    for f in FIX_ORDER:
        res = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", f"results/exp/stage4/m_{f}/eval_x1.json", optional=True)
        worth = ""
        if res:
            net = {b: r["lost"] - r["gained"] for b, r in res.items()}
            worst = max(net, key=net.get)
            worth = f"{sum(net.values())} <span class='sub'>most on the {NAMES[worst].lower()}, {net[worst]}</span>"
        name, before, after = FIX_TEXT[f]
        trows.append([f"<b>{name}</b>", f'<span class="was">{before}</span>', after, worth])
    n = sum(r["flights"] for r in s4(D).values())
    cols = [dict(label="published", value=mean_fail(D, "stage4/base"), cls="old")]
    for i, f in enumerate(FIX_ORDER[:-1], 1):
        d = D.opt(f"results/exp/stage4/c{i:02d}_{f}/eval_x1.json")
        if d:
            cols.append(dict(label="+ " + FIX_LABEL[f], value=sec_c.mean_fail(d), cls="new"))
    cols.append(dict(label="+ " + FIX_LABEL[FIX_ORDER[-1]], value=mean_fail(D, "stage4/v6"), cls="new"))
    steps = fig(svg.columns(cols, w=1000, h=330, label="Flights without three laps as the fixes are added", ylab="flights without three laps", digits=2),
                f"<b>The fixes added one at a time, in closed loop.</b> Share of flights that do not finish three laps, mean over the seven track sets, {n:,} flights per column, detector noise model.",
                wide=True) if len(cols) == len(FIX_ORDER) + 1 else ""  # fmt: skip
    rounds = [("published", "stage4/base", "old"), ("round 1\nnine bench fixes", "stage4_iter1/v6", "mute"),
              ("round 2\nentry-side prior", "stage4_iter2/v6_entry", "mute"), ("round 3\nstandstill rule", "stage4_iter3/v6", "mute"),
              ("round 4, v6\nsplit-S repairs", "stage4/v6", "new")]  # fmt: skip
    rcols = [dict(label=lab, value=sec_c.mean_fail(d), cls=cls) for lab, run, cls in rounds if (d := D.opt(f"results/exp/{run}/eval_x1.json"))]
    path = ""
    if len(rcols) == len(rounds):
        path = (fig(svg.columns(rcols, w=760, h=300, label="Flights without three laps after each round of closed-loop testing", ylab="flights without three laps", digits=2),
                    "<b>How v6 got here.</b> Same measure after each round of closed-loop testing. Round 4 gave back a little on the flat tracks so that the preset also holds on the split-S.")
                + "<p>The fixes came from a bench on my laptop first. Closed loop then showed what the bench had missed, twice on the "
                  "flat tracks and once on the split-S, where an earlier version of v6 crashed in the dive. The full report has each "
                  "round.</p>")  # fmt: skip
    return f"""
<p class="lede">Every fix is one option of the estimator's configuration. This is what each replaced, and what it is
worth when it is taken out of v6 again on the same {n:,} flights.</p>
{table(["Fix", "Published estimator", "v6", "Flights it is worth"], trows, num=(3,), wide=True, wrapfirst=True)}
{steps}
{path}
"""


def open_points(D) -> str:
    L = levels_data(D)
    res = L["noise"]
    cd = res["climb_dive"]
    kn = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6/eval_x1_known.json", optional=True)
    known = f" Told which gate comes first, v6 completes {pct(kn['climb_dive']['b_3laps'])} of the same flights." if kn else ""
    ev = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6_ev5/eval_x1.json", optional=True)
    relock = (f" Letting v6 change its mind sooner, a faster relock, wins {ev['climb_dive']['gained']} of its flights back and "
              f"loses {ev['climb_dive']['lost']}." if ev else "")  # fmt: skip
    won, lost = sum(r["gained"] for r in res.values()), sum(r["lost"] for r in res.values())
    lp = [D.opt(f"results/exp/diag_lost/{b}_x1_pair.json") for b in ("random", "layouts")]
    traced = "They are real flights and I have not traced them all."
    if all(lp):
        w = sum(p["lost_by_b"]["v6"]["wrong_at_start"] for p in lp)
        never = sum(p["lost_by_b"]["v6"]["never_right"] for p in lp)
        traced = f"Traced, {w} of them start with the wrong next gate, and in {never} v6 has not put it right when the flight ends."
    sp = L["unreal_split"]
    wall = [D.get(f"results/exp/stage4/{r}/eval_x1.json")["wall_s"] for r in ("base", "v6")]

    def card(tag, head, body):
        return f'<div class="fix"><span class="tag">{tag}</span><h4>{head}</h4><p>{body}</p></div>'

    p6 = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/p6/eval_x1.json", optional=True)
    if p6:
        lose = [NAMES[n].lower() for n, r in sec_c.ordered(p6).items() if r["p_mcnemar"] < 0.05 and r["gained"] < r["lost"]]
        policy_card = card("limit", "One training run", "The policy retrained on v6, below, is one run of the published recipe"
                           + (f". It loses on the {' and the '.join(lose)}" if lose else "")
                           + ", and part of each difference may come from the run. Everything above uses the published policy.")  # fmt: skip
    else:
        policy_card = card("limit", "The policy was not retrained", "It learned to fly on the published estimator and its errors. The numbers show what the estimator alone buys.")
    ue = L["unreal"]
    per = sorted({r["flights"] for r in ue.values()})
    if per[-1] >= 100:
        sim_card = card("limit", "Simulation only, one Unreal scene",
                        f"Nothing here has flown. The Unreal runs have {' and '.join(map(str, per))} flights per flat track and "
                        f"{sp['flights']} on the split-S, all in the one scene the project uses.")  # fmt: skip
    else:
        sim_card = card("limit", "Simulation only, small Unreal samples",
                        "Nothing here has flown. The Unreal runs have 24 or 48 flights per track in one scene, so they check the "
                        "direction and the noise-model level carries the statistics.")  # fmt: skip

    return f"""
<p class="lede">The comparison is not all one way. These are the places where v6 does not help, or costs something.</p>
<div class="fixes wide">
{card("open", f"The climb and dive stays at {pct(cd['b_3laps'])}", f"Four of its legs look the same from the first two gates, so the camera cannot tell where the lap starts. No estimator rule can supply that.{known}{relock}")}
{card("cost", f"v6 loses {lost} flights the published estimator completed", f"That is against {won:,} flights won, on the seven six-gate track sets with the detector noise model. {traced}")}
{"" if sp["p_mcnemar"] < 0.05 else card("level", "No clear gain on the split-S in Unreal", f"v6 completes {sec_c.n3(sp, 'b')} of {sp['flights']} flights there and the published estimator {sec_c.n3(sp, 'a')}. An earlier version of v6 crashed in the dive, and two changes came out of that. At the noise-model level v6 is ahead on this track, {pct(L['acro']['a_3laps'])} to {pct(L['acro']['b_3laps'])}.")}
{card("cost", f"Bulk evaluation takes {100 * (wall[1] / wall[0] - 1):.0f}% longer", f"The noise-model run of all seven track sets took {wall[1]:.0f} s on v6 and {wall[0]:.0f} s on the published estimator. For one drone the step time is the same.")}
{policy_card}
{sim_card}
</div>
"""


def policy(D) -> str:
    """The policy retrained on v6 against the published policy on v6, and the published system, the same flights."""
    levels = sec_c.retrained_levels(D)
    x1 = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/p6/eval_x1.json", optional=True)
    if not levels or not x1:
        return ""
    x1 = sec_c.ordered(x1)
    nx = next(vp for label, _, vp in levels if label == "Noise model, detector noise")
    best = max(x1, key=lambda n: x1[n]["gained"] - x1[n]["lost"])
    worst = min(x1, key=lambda n: x1[n]["gained"] - x1[n]["lost"])
    chart = sec_c.paired_fig(x1, "Three-lap rate on v6, published policy against the policy retrained on v6", lo=90,
                             names=("published policy", "retrained policy"))  # fmt: skip
    why = ""
    dp = D.opt("results/exp/diag_policy/climb_dive_x1_pair.json")
    if dp and best == "climb_dive":
        w = dp["lost_by_a"]
        why = (f" Traces of the climb and dive show why. After a wrong start the published policy loses sight of the gates, "
               f"{w['published']['in_view'][0]:.1f} in view per frame at first and {w['published']['in_view'][-1]:.1f} by the third "
               f"second, and v6 changes its mind at a median of {w['published']['first_change_s']:.1f} s. The retrained policy keeps "
               f"them in view, and v6 puts the start right at a median of {w['retrained']['right_again_s'][1]:.1f} s.")  # fmt: skip
    return f"""
<p class="lede">Everything above uses the published policy. As a separate test I trained the policy again on v6 with the
published recipe and flew the same flights.</p>
{fig(chart, "<b>Published policy against the retrained policy, both on v6,</b> detector noise model, 2,048 flights per track set, with 95% intervals.")}
{sec_c.retrained_table(levels)}
<p>Over the seven track sets with the detector noise model the retrained policy wins {nx["gained"]} flights from the
published policy on v6 and loses {nx["lost"]}, {sec_c.p_text(nx["p"])}. The {NAMES[best].lower()} goes from
{pct(x1[best]["a_3laps"])} to {pct(x1[best]["b_3laps"])}, and the {NAMES[worst].lower()} the other way, from
{pct(x1[worst]["a_3laps"])} to {pct(x1[worst]["b_3laps"])}.{why}</p>
"""


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


@functools.cache
def diffstat() -> list[tuple[str, int, int, bool]]:
    """(path under fpv-racing/, lines added, lines removed, new file) for this tree against the published commit.
    Files that are not committed yet count too."""
    new = {ln.split("\t")[1] for ln in _git("diff", "--name-status", "--diff-filter=A", BASE, "--", "fpv-racing").splitlines()}
    rows = []
    for line in _git("diff", "--numstat", BASE, "--", "fpv-racing").splitlines():
        added, removed, path = line.split("\t")
        rows.append((path.removeprefix("fpv-racing/"), int(added), int(removed), path in new))
    for path in _git("ls-files", "--others", "--exclude-standard", "fpv-racing").splitlines():
        rows.append((path.removeprefix("fpv-racing/"), len((REPO / path).read_text(errors="replace").splitlines()), 0, True))
    return rows


@functools.cache
def estimator_lines() -> tuple[int, int]:
    """(lines added to fpv/perception/estimator.py since the published commit, how many of them are comment lines)."""
    diff = _git("diff", BASE, "--", "fpv-racing/fpv/perception/estimator.py")
    added = [ln[1:] for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    return len(added), sum(ln.strip().startswith("#") for ln in added)


def repo(D) -> str:
    rows = diffstat()
    mod, new = [r for r in rows if not r[3]], [r for r in rows if r[3]]
    chart = svg.stacked(
        [dict(label=p, added=a, removed=r) for p, a, r, _ in sorted(mod, key=lambda r: -r[1])]
        + [dict(label=p, new=a) for p, a, _, _ in sorted(new, key=lambda r: -r[1])],
        [("added", "bar-good", "lines added"), ("removed", "bar-bad", "lines removed"), ("new", "bar-new", "lines in a new file")],
        label="Lines changed per file of the repository", label_w=270, row_h=24)  # fmt: skip
    aspects = [
        ["State estimator", "One behaviour, the published one.", f"The same by default. <code>--est v6</code> turns on {len(FIX_ORDER)} fixes."],
        ["Evaluation output", "A summary per run.", "Also the outcome of every flight, so two runs compare flight by flight."],
        ["Tests", "Ten check scripts run by hand, no test suite.", f"{test_count()} tests in <code>tests/</code> that need no simulator and run in under a minute."],
        ["Diagnosis", "Summary numbers of the estimator's errors.", "Traces of what the estimator believed at every step of a failed flight, sheets drawn from them, and a comparison of two traces of the same flights."],
        ["Dependencies", "An install line without versions.", "<code>requirements-sim.txt</code> with the versions that ran here."],
        ["README run steps 3 and 5", "Stop with an argument error.", "Match the script they call."],
        ["Hardware it runs on", "One node with six H100s.", "Also one 24 GB card, in slices of 256 flights and with four Unreal instances."],
        *([["Policies", "Trained on the published estimator.", "Also the general and the split-S policy trained on v6 with the published recipe, in <code>fpv-improvements/results/train/</code>."]]
          if D.opt("results/train/est_rand_v6/config.json") and D.opt("results/train/est_acro_v6/config.json") else []),
    ]  # fmt: skip
    est_added, est_comments = estimator_lines()
    return f"""
<p class="lede">The work is the commits on top of <code>{BASE}</code>. Run <code>git diff {BASE} -- fpv-racing</code> to
read the code changes.</p>
{table(["", "Before", "Now"], [[f"<b>{a}</b>", f'<span class="was">{b}</span>', c] for a, b, c in aspects], wrapfirst=True)}
{fig(chart, f"<b>What changed in <code>fpv-racing/</code>.</b> {sum(r[1] for r in mod):,} lines added and {sum(r[2] for r in mod)} removed in {len(mod)} existing files, and {sum(r[1] for r in new):,} lines in {len(new)} new files. Of the {est_added} lines added to the estimator, {est_comments} are comments that say what an option is for and what it measured.")}
"""


def timeline(D) -> str:
    return """
<p class="lede">The first version took two days on a shared workstation, with a night on a laptop in between. The open
points ran a week later.</p>
<ul class="timeline">
<li><time>Nov 22, daytime</time>A work folder on the server, the environment, the checkpoints. The teachers rerun and match. The published pipeline measured on 2,048 flights per track, and its failed flights traced step by step.</li>
<li class="bad"><time>Nov 22, 16:27</time>One of the two graphics cards drops off the bus under my load. The reboot hangs and the server is unreachable until the next morning.</li>
<li><time>Night</time>With no server I build a kinematic bench on the laptop and develop nine estimator fixes on it, each off by default, with tests.</li>
<li><time>Nov 23, 09:00</time>The server is back. I restart the three web servers that did not come up, at your request.</li>
<li><time>Nov 23, morning</time>Closed loop, rounds 1 to 3. The bench preset loses figure-8 flights to a half-turn twin, which the entry-side prior fixes. The slalom still hovers, which the standstill rule fixes.</li>
<li><time>Nov 23, midday</time>The same flights with the real detector, on rendered frames and in Unreal. Ablation, known start, videos.</li>
<li class="bad"><time>Nov 23, 13:00 to 15:15</time>The split-S check fails. Two faults found and repaired, one at the noise-model level and one in Unreal.</li>
<li><time>Nov 23, 15:18 to 17:06</time>Every run on the v6 side repeated with the final preset.</li>
<li><time>Nov 23, 17:27</time>The full report built. The tests pass on the laptop and on the server.</li>
<li><time>Nov 23, evening</time>This page, from the same result files.</li>
<li class="bad"><time>Nov 30, afternoon</time>At your request, load tests of both cards. Card 1 drops off the bus at 300 W per card. After you worked on the cards, both run 19 minutes at full load without a fault.</li>
<li><time>Dec 1, 18:44 to 22:49</time>On card 0, a faster relock, traces of the flights v6 loses and of the split-S dive, and both policies trained again on v6 and flown at every level.</li>
<li><time>Dec 1, 22:49 to Dec 2, 13:21</time>240 Unreal flights per track on both estimators, then the rest of the synthetic-renderer flights. No GPU fault in the 18.6 hours of runs.</li>
<li><time>Dec 2, afternoon</time>Both pages rebuilt from the new result files.</li>
</ul>
"""


def more(D) -> str:
    return f"""
<p class="lede">This page is the short, visual version. The detail is in these places.</p>
{table(["Where", "What it holds"], [
    [f'<a href="{FULL}">{FULL}</a>', "The full report, with the project, the reproduction, the diagnosis with failure sheets, the causes in the code, every fix, all result tables, the GPU fault and the limits."],
    ["<code>fpv-racing/README.md</code>", "A new section, Estimator v6, with the result tables and the commands."],
    ["<code>fpv-improvements/WORKLOG.md</code>", "The run record with every intermediate result, and how to rerun."],
    ["<code>fpv-improvements/results/</code>", "The result files this page is drawn from."],
], wrapfirst=True)}
<pre><code><span class="c"># the comparison on this page, from the repository folder</span>
P=runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl
python scripts/eval_est.py --policy $P --conditions x1 --out runs/exp/stage4/base
python scripts/eval_est.py --policy $P --conditions x1 --out runs/exp/stage4/v6 --est v6
python scripts/compare_runs.py runs/exp/stage4/base/eval_x1.json runs/exp/stage4/v6/eval_x1.json</code></pre>
{callout("<p>Card 1 of the server has logged the same fault 19 times between Aug 20 and Nov 30, four of them after Nov 22. One of those came in a load test at 300 W per card, far below what the power supply is rated for, which points at the card, its cable or its slot. In 16 of the 19 card 0 needed a reboot too. Since the owner worked on the cards on Nov 30 there has been no fault, through 19 minutes of full load on both cards and 18.6 hours of my runs on card 0, but card 1 has carried little load in that time.</p>", "warn", "One thing that is not about the code")}
"""


def sections(D) -> list[tuple[str, str, str]]:
    return [
        ("glance", "What you gave me and what is there now", glance(D)),
        ("repro", "The baseline holds", repro(D)),
        ("same", "One flight, both estimators", same_flight(D)),
        ("levels", "Before and after at every level", levels(D)),
        ("inside", "What changed inside the estimator", inside(D)),
        ("open", "What v6 does not fix", open_points(D)),
        *([("policy", "A policy trained on v6", p)] if (p := policy(D)) else []),
        ("repo", "The repository, before and after", repo(D)),
        ("timeline", "What I did, in order", timeline(D)),
        ("more", "Where the detail is", more(D)),
    ]


def footer(D) -> str:
    return ("Every number on this page is read from a result file at build time, counted from the repository, or quoted from "
            "its README. Hover a mark for its value.")  # fmt: skip

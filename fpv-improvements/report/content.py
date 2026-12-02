"""The report's sections in order, the hero and the footer."""

from __future__ import annotations

import sec_a
import sec_b
import sec_c
from common import NAMES, PUBLISHED, pct, pending, table

TITLE_PLAIN = "Where the FPV racing pipeline loses its flights"
TITLE_HTML = "Where the racing pipeline <em>loses its flights</em>"


def _bench(D):
    cum = D.get("tests/explore_cumulative.json")
    if not cum:
        return None
    keys = [k for k in cum if k.endswith("| noisy")]
    return cum[keys[0]], cum[keys[-1]]


def _s4(D, cond: str = "x1"):
    """Stage-4 pair (published, v6) at one noise level: mean failure shares [percent] and the paired comparison."""
    a, b = f"results/exp/stage4/base/eval_{cond}.json", f"results/exp/stage4/v6/eval_{cond}.json"
    res = sec_c.paired(D, a, b)
    if res is None:
        return None
    return sec_c.mean_fail(D.get(a)), sec_c.mean_fail(D.get(b)), sec_c.ordered(res)


def _unreal(D, block: str):
    res = sec_c.unreal_paired(D)
    return res.get(block) if res else None


def _count(r, side: str) -> str:
    return f"{round(r[side + '_3laps'] * r['flights'])} of {r['flights']}"


def hero(D) -> str:
    retrained = D.opt("results/exp/stage4/p6/eval_x1.json") is not None
    lead = ("The repository teaches a simulated quadrotor to race through gates from its camera. I rebuilt it on a workstation "
            "with two RTX 4090s, checked its published numbers, and traced the failures of its newest system to the written state "
            "estimator between the gate detector and the flight policy. The fixes are estimator code. "
            + ("The main results use the published networks, and a policy retrained on the fixed estimator is a separate test "
               "at the end." if retrained else "No network was retrained."))  # fmt: skip
    meta = ["rl-experiments / fpv-racing at 1e63a62", "published policy and detector checkpoints", "one RTX 4090", "simulation only"]
    stats = []
    s4 = _s4(D)
    if s4:
        n = sum(r["flights"] for r in s4[2].values())
        stats.append(dict(k="Flights without three laps", **{"from": f"{s4[0]:.1f}%"}, v=f"{s4[1]:.1f}%",
                          d=f"Detector noise model, {n:,} flights on seven track sets, the same flights for both estimators."))  # fmt: skip
        f8 = s4[2]["figure8"]
        stats.append(dict(k="Figure-8, three laps", **{"from": pct(f8["a_3laps"])}, v=pct(f8["b_3laps"]),
                          d=f"{f8['flights']:,} flights. {f8['gained']} won, {f8['lost']} lost."))  # fmt: skip
    ue = _unreal(D, "slalom")
    if ue:
        stats.append(dict(k="Slalom in Unreal, three laps", **{"from": _count(ue, "a")}, v=_count(ue, "b"),
                          d=f"Unreal frames, real detector. {ue['gained']} flights won, {ue['lost']} lost."))  # fmt: skip
    b = _bench(D)
    if b:
        stats.append(dict(k="Bench flights shown a wrong next gate", **{"from": pct(b[0]["spell_frac"])}, v=pct(b[1]["spell_frac"]),
                          d="480 kinematic flights with detector noise, wrong for 0.3 s or longer."))  # fmt: skip
    return sec_a.hero(D, TITLE_HTML, lead, meta, stats)


def summary(D) -> str:
    traced = 0
    for t in ("figure8", "slalom", "climb_dive"):
        for c in ("perfect", "x1"):
            s = D.get(f"results/diag/{t}_{c}_stats.json")
            traced += s["failed"] if s else 0
    n_fix = {9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}[len(sec_b.FIX_ORDER)]
    steps = [
        ("Read", "The repository, its README and both model pages, checked against the code."),
        ("Rebuild", "One folder on a shared workstation: Python, JAX, Crazyflow, Unreal, the published checkpoints."),
        ("Reproduce", "The teachers and the pipeline, on one RTX 4090 instead of six H100s."),
        ("Diagnose", f"What the estimator believed at every step of {traced:,} failed flights."),
        ("Fix", f"{n_fix} options in the written estimator, all off by default."),
        ("Verify", "The same flights on both estimators at three levels of test"
                   + (", then a policy retrained on v6." if D.opt("results/exp/stage4/p6/eval_x1.json") else ".")),
    ]
    items = []
    rc = D.get("results/repro/teacher_circuit.json")
    if rc:
        r, pc = rc["randomised"], PUBLISHED["circuit_teacher"]
        items.append(f"<b>The published numbers hold on other hardware.</b> The circuit teacher completes "
                     f"{round(r['frac_3_laps'] * r['episodes']):,} of {r['episodes']:,} randomised flights at "
                     f"{r['lap_time_s']['flying_mean']:.2f} s a lap. The README says {pc['three_laps']:.0f}% and {pc['lap']:.2f} s. "
                     f"The seven track-teacher rows match to the hundredth of a second.")  # fmt: skip
    f8d = D.get("results/diag/figure8_perfect_stats.json")
    if f8d:
        crashes = f8d["failed"] - f8d["outcome"].get("time_limit", 0)
        items.append(f"<b>The pipeline loses its flights in the written estimator, not in the networks.</b> On the figure-8 with "
                     f"exact gate corners, {f8d['crashes_with_pose_wrong_before']} of {crashes} crashes come after the policy was "
                     f"shown its next gate in the wrong place.")  # fmt: skip
    s4 = _s4(D)
    if s4:
        n = sum(r["flights"] for r in s4[2].values())
        worst_p = max(r["p_mcnemar"] for r in s4[2].values())
        cd = s4[2]["climb_dive"]
        items.append(f"<b>{n_fix} estimator options, preset <code>--est v6</code>, cut the failures from {s4[0]:.1f}% to {s4[1]:.1f}%</b> "
                     f"of {n:,} flights with the detector noise model. Every one of the seven track sets improves, each with "
                     f"{sec_c.p_text(worst_p).replace('p <', 'p below').replace('p =', 'p at most')} in a paired test. The figure-8 goes from "
                     f"{pct(s4[2]['figure8']['a_3laps'])} to {pct(s4[2]['figure8']['b_3laps'])} and the slalom from "
                     f"{pct(s4[2]['slalom']['a_3laps'])} to {pct(s4[2]['slalom']['b_3laps'])}.")  # fmt: skip
    s5 = sec_c.paired(D, "results/exp/stage5/base/pooled.json", "results/exp/stage5/v6/pooled.json")
    if s5 and "random" in s5:
        r = s5["random"]
        named = [t for n, t in s5.items() if n != "random"]
        named_txt = (f", and the six named tracks from {pct(sum(t['a_3laps'] for t in named) / len(named))} to "
                     f"{pct(sum(t['b_3laps'] for t in named) / len(named))} on average over {named[0]['flights']:,} flights each"
                     if len(named) == 6 else "")  # fmt: skip
        items.append(f"<b>With the real detector on rendered frames</b> the unseen random tracks go from {pct(r['a_3laps'])} to "
                     f"{pct(r['b_3laps'])} over the same {r['flights']:,} flights, with {r['gained']} flights won and {r['lost']} "
                     f"lost, {sec_c.p_text(r['p_mcnemar'])}{named_txt}.")  # fmt: skip
    ue = sec_c.unreal_paired(D)
    if ue:
        import compare_runs

        n = sum(r["flights"] for r in ue.values())
        a3, b3 = sum(sec_c.n3(r, "a") for r in ue.values()), sum(sec_c.n3(r, "b") for r in ue.values())
        won, lost = sum(r["gained"] for r in ue.values()), sum(r["lost"] for r in ue.values())
        tracks = " and ".join("the " + NAMES[t].lower() for t in ue)
        items.append(f"<b>In Unreal</b>, on {n} flights of {tracks}, the published estimator completes {a3} and v6 {b3}. "
                     f"v6 wins {won} flights and loses {lost or 'none'}, {sec_c.p_text(compare_runs.mcnemar_exact(won, lost))}.")  # fmt: skip
    sp = sec_c.unreal_paired(D, tracks=("split_s",))
    ac = sec_c.paired(D, "results/exp/acro/base/acro_est_x1.json", "results/exp/acro/v6/acro_est_x1.json", optional=True)
    if sp and ac:
        s, r = sp["split_s"], ac["split_s"]
        a3, b3 = sec_c.n3(s, "a"), sec_c.n3(s, "b")
        other = "as the published estimator does" if a3 == b3 else f"the published estimator {a3}"
        items.append(f"<b>The split-S, the acrobatic track with its own policy, changed the preset.</b> An earlier version of "
                     f"v6 crashed in its dive. v6 as it stands completes {b3} of {s['flights']} Unreal flights there, {other}, "
                     f"and at the noise-model level it goes from {pct(r['a_3laps'])} to {pct(r['b_3laps'])}.")  # fmt: skip
    if s4:
        cd = s4[2]["climb_dive"]
        kn = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6/eval_x1_known.json")
        known = f" Told which gate comes first, v6 completes {pct(kn['climb_dive']['b_3laps'])} of the same flights." if kn else ""
        ev = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6_ev5/eval_x1.json", optional=True)
        relock = (f" Letting v6 give up a wrong belief sooner wins {ev['climb_dive']['gained']} of its flights back and loses "
                  f"{ev['climb_dive']['lost']}." if ev else "")  # fmt: skip
        items.append(f"<b>The climb and dive stays at {pct(cd['b_3laps'])}.</b> Four of its legs look the same from the first two "
                     f"gates, so the camera cannot tell where the lap starts.{known}{relock}")  # fmt: skip
    p6 = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/p6/eval_x1.json", optional=True)
    if p6:
        p6 = sec_c.ordered(p6)
        best = max(p6, key=lambda n: p6[n]["gained"] - p6[n]["lost"])
        lose = [NAMES[n].lower() for n, r in p6.items() if r["p_mcnemar"] < 0.05 and r["gained"] < r["lost"]]
        mf = [sec_c.mean_fail(D.get(f"results/exp/stage4/{r}/eval_x1.json")) for r in ("v6", "p6")]
        items.append(f"<b>A policy retrained on v6</b> with the published recipe fails {mf[1]:.2f}% of the noise-model flights on "
                     f"average, against {mf[0]:.2f}% for the published policy on v6. It gains most on the {NAMES[best].lower()}, "
                     f"{pct(p6[best]['a_3laps'])} to {pct(p6[best]['b_3laps'])}"
                     + (f", and loses on the {' and the '.join(lose)}." if lose else "."))  # fmt: skip
    items.append("<b>One graphics card failed under my load on the first evening</b> and the server was down until the next "
                 "morning. Every job since runs on the other card through a wrapper that refuses to start on a faulty GPU.")  # fmt: skip
    return f"""
<div class="steps wide">{"".join(f'<div class="step"><div class="t">{t}</div><div class="s">{s}</div></div>' for t, s in steps)}</div>
<div class="tldr"><ul>
{"".join(f"<li>{i}</li>" for i in items)}
</ul></div>
"""


def limits(D) -> str:
    s4 = _s4(D)
    if not s4:
        return pending("results/exp/stage4")
    parts = [f"{r['lost']} on the {NAMES[n].lower()}" for n, r in s4[2].items()]
    lost = (", ".join(parts[:-1]) + " and " + parts[-1]).replace("the clockwise,", "the clockwise circuit,")
    ue = sec_c.unreal_paired(D)
    big = D.opt("results/exp/unreal/v6_big/slalom.json") is not None
    ue_li = ("<li><b>Small Unreal samples.</b> The noise-model level carries the statistical weight, and the Unreal runs check "
             "that the direction holds with real frames.</li>")  # fmt: skip
    if ue:
        n_ue = sum(r["flights"] for r in ue.values())
        if big:
            ue_li = (f"<li><b>One Unreal scene.</b> The Unreal comparison has {n_ue} flights on {len(ue)} tracks, all in the one "
                     f"scene the project uses. Another scene, other light or other gate textures could move the detector "
                     f"more than the estimator.</li>")  # fmt: skip
        else:
            ue_li = (f"<li><b>Small Unreal samples.</b> The Unreal comparison has {n_ue} flights on {len(ue)} track"
                     f"{'s' if len(ue) > 1 else ''}, all in one scene. Intervals on samples of this size are tens of points wide. "
                     f"The noise-model level carries the statistical weight, and the Unreal runs check that the direction holds "
                     f"with real frames.</li>")  # fmt: skip
    ue_next = ("<li><b>Fly the pipeline in other Unreal scenes.</b> Every Unreal flight here is in the same scene.</li>" if big else
               "<li><b>Evaluate more Unreal flights</b> per track, several hundred, so that the Unreal level can carry a result alone.</li>")  # fmt: skip
    wall = [D.get(f"results/exp/stage4/{r}/eval_x1.json")["wall_s"] for r in ("base", "v6")]
    n = sum(r["flights"] for r in s4[2].values())
    lat = [D.opt(f"results/exp/latency/bench_{k}.json") for k in ("base", "v6")]
    lat_txt = "I did not time the full control step with the detector."
    if all(lat):
        a, b = (x["batch_1"]["onboard_det_est_policy_ms"]["median"] for x in lat)
        lat_txt = (f"For one drone the difference does not show. Detector, estimator and policy together take {b:.2f} ms per "
                   f"frame with v6 and {a:.2f} ms with the published estimator on this card, and a control step is 20 ms. "
                   f"The README gives {PUBLISHED['pipeline']['step_ms']} ms on an RTX PRO 4000.")  # fmt: skip
    sp = sec_c.unreal_paired(D, tracks=("split_s",))
    sp_txt = ""
    if sp:
        s = sp["split_s"]
        a3, b3 = sec_c.n3(s, "a"), sec_c.n3(s, "b")
        sp_txt = (f"In Unreal it completes {b3} of {s['flights']} flights there and the published estimator {a3}, with "
                  f"{s['gained']} flights won and {s['lost']} lost, {sec_c.p_text(s['p_mcnemar'])}"
                  + (", a difference that could be chance. " if s["p_mcnemar"] >= 0.05 else ". ")
                  if a3 != b3 else f"In Unreal it completes {b3} of {s['flights']} flights there, as the published estimator does. ")  # fmt: skip
    ev = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6_ev5/eval_x1.json", optional=True)
    ev3 = sec_c.paired(D, "results/exp/stage4_iter3/v6/eval_x1.json", "results/exp/stage4_iter3/v6_ev5/eval_x1.json", optional=True)
    ev_txt = ""
    if ev:
        cd = ev["climb_dive"]
        calm = all(r["lost"] <= r["gained"] or r["p_mcnemar"] >= 0.05 for r in ev.values())
        ev_txt = (f"<li><b>Put the faster relock in the preset</b> once it holds in Unreal. At the noise-model level it wins "
                  f"{cd['gained']} climb-and-dive flights and loses {cd['lost']}"
                  + (", and no track set gets worse by more than chance.</li>" if calm else ".</li>"))  # fmt: skip
    elif ev3:
        cd = ev3["climb_dive"]
        ev_txt = (f"<li><b>Try a faster relock.</b> In one run with the preset of round 3, halving the evidence a relock needs "
                  f"won {cd['gained']} flights and lost {cd['lost']} on the climb and dive. Over the seven track sets it won "
                  f"{sum(r['gained'] for r in ev3.values())} and lost {sum(r['lost'] for r in ev3.values())}, so it is not in v6, "
                  f"but it is the first thing I would test again.</li>")  # fmt: skip
    traced = D.opt("results/exp/diag_lost/layouts_x1_pair.json") is not None
    lost_txt = ("I traced them above. Most start with the wrong next gate, and v6 puts it right too late. Against the flights "
                "won they are few, but they are real flights." if traced else
                "Each of these numbers is small against the flights won, but they are real flights and I have not traced them all.")  # fmt: skip
    dive_txt = ("" if D.opt("results/exp/diag_acro/split_s_perfect_pair.json") else
                "<li><b>Understand the split-S dive.</b> The course-order prior is out and I cannot say why it hurt. That track "
                "deserves traces of its own, as the flat tracks had.</li>")  # fmt: skip
    p6 = sec_c.paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/p6/eval_x1.json", optional=True)
    if p6:
        lose = [NAMES[n].lower() for n, r in sec_c.ordered(p6).items() if r["p_mcnemar"] < 0.05 and r["gained"] < r["lost"]]
        policy_li = ("<li><b>One training run.</b> The policy retrained on v6 is one run of the published recipe. It completes "
                     "more flights than the published policy on v6"
                     + (f" but loses on the {' and the '.join(lose)}" if lose else "")
                     + ", and part of each difference may come from the run rather than from the estimator. The rest of this "
                     "report uses the published policy.</li>")  # fmt: skip
        policy_traced = D.opt("results/exp/diag_policy/climb_dive_x1_pair.json") is not None
        policy_next = ("<li><b>Train the policy on v6 with more seeds</b>"
                       + (f", and find out why the retrained policy loses on the {' and the '.join(lose)}" if policy_traced and lose else
                          "" if policy_traced else ", and trace how the retrained policy flies the start of the climb and dive")
                       + ".</li>")  # fmt: skip
    else:
        policy_li = ("<li><b>One policy.</b> The published policy learned to fly on the published estimator and its errors. It "
                     "was not retrained on v6, so the results show what the estimator alone buys. A policy trained on v6 could "
                     "gain more, or could have learned habits that v6 no longer needs.</li>")  # fmt: skip
        policy_next = "<li><b>Retrain the policy on v6</b> with the published recipe and compare on the same flights.</li>"
    return f"""
<p class="lede">What the numbers above do not show, and what I would do with more time on the machine.</p>
<h3>Limits</h3>
<ul>
<li><b>Simulation only.</b> Nothing here has flown. The detector noise model and the Unreal scene are the project's own.</li>
<li><b>The split-S result is thin.</b> v6 was built on the flat tracks and repaired for the split-S after one failed
check. {sp_txt}Another track that doubles back or flies inverted could show a fault these did not.</li>
{policy_li}
<li><b>v6 loses some flights the published estimator completed.</b> With the detector noise model that is {lost}.
{lost_txt}</li>
<li><b>The standstill rule leans on the policy.</b> It works because this policy hovers when it is shown a course it
cannot fly. A policy that flies on regardless would never trigger it.</li>
{ue_li}
<li><b>Thresholds tuned by hand.</b> The weights of the priors were set on the kinematic bench and checked in closed
loop on the same seven track sets. The random tracks are generated, not hand-picked, which is some protection against
fitting the named layouts.</li>
<li><b>More work per step in bulk.</b> v6 scores more matchings per step. The noise-model evaluation of {n:,} flights
took {wall[1]:.0f} s on v6 against {wall[0]:.0f} s on the published estimator, compilation included. {lat_txt}</li>
</ul>
<h3>What I would do next</h3>
<ul>
<li><b>Give the pipeline its start gate</b> when the track has legs that look alike, or let the policy look around
before it commits. The measurement above says how much that is worth.</li>
{dive_txt}
{ev_txt}
{policy_next}
{ue_next}
<li><b>Watch card 1 under its next long load.</b> It has not faulted since the owner worked on the cards, but it has
carried little load since.</li>
</ul>
"""


def appendix(D) -> str:
    files = table(["Path", "What it holds"], [
        ["<code>fpv/perception/estimator.py</code>", "The state estimator. Options and the <code>v6</code> preset are in <code>EstConfig</code> and <code>PRESETS</code>."],
        ["<code>fpv/perception/geometry.py</code>", "Corners to gate pose. <code>size_range</code> selects the range estimate."],
        ["<code>tests/</code>", "Kinematic bench and tests."],
        ["<code>scripts/eval_est.py</code>, <code>compare_runs.py</code>", "Noise-model evaluation and the paired comparison."],
        ["<code>scripts/eval_stage5.py</code>, <code>pool_stage5.py</code>", "Synthetic-renderer evaluation in slices, and pooling."],
        ["<code>scripts/stage6_unreal.py</code>", "Unreal evaluation."],
        ["<code>scripts/diag_belief.py</code>, <code>diag_belief_plot.py</code>, <code>diag_pair.py</code>", "Belief traces of failed flights, the sheets drawn from them, and how the flights two estimators end differently start."],
        ["<code>scripts/train_est.py</code>, <code>train_est_acro.py</code>", "Policy training. <code>--est v6</code> trains on the preset."],
        ["<code>../fpv-improvements/results/train/</code>", "The two policies trained on v6: arguments, training log and final checkpoint."],
    ], wrapfirst=True)  # fmt: skip
    return sec_c.appendix(D) + files


def sections(D) -> list[tuple[str, str, str]]:
    return [
        ("summary", "Summary", summary(D)),
        ("project", "What the project is", sec_a.project(D)),
        ("repro", "Rebuilding it on another machine", sec_a.repro(D)),
        ("diagnosis", "Where the flights are lost", sec_a.diagnosis(D)),
        ("causes", "Six causes in the written code", sec_b.causes(D)),
        ("fixes", "The v6 estimator", sec_b.fixes(D)),
        ("results", "Closed-loop results", sec_c.results(D)),
        ("repo", "Other changes to the repository", sec_c.repo_changes(D)),
        ("incident", "The GPU fault", sec_c.incident(D)),
        ("limits", "Limits and what I would do next", limits(D)),
        ("appendix", "How to run it", appendix(D)),
    ]


def footer(D) -> str:
    return ("Every number in this report is read from a result file at build time or quoted from the repository README. "
            "Charts are drawn from the same files. Hover a mark for its value.")  # fmt: skip


_ = PUBLISHED  # quoted numbers live in common.PUBLISHED

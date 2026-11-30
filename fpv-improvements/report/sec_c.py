"""Report sections: closed-loop results, other repository changes, the GPU fault, limits, how to run."""

from __future__ import annotations

import json

import svg
from common import BLOCKS, NAMES, PUBLISHED, callout, chip, fig, pct, pending, table, test_count
from sec_b import FIX_LABEL, FIX_ORDER


def paired(D, a_rel: str, b_rel: str, optional: bool = False):
    """compare_runs over two result files, or None while one is missing. ``optional``: the section stands without
    this pair, so a missing file is not reported."""
    get = D.opt if optional else D.get
    if get(a_rel) is None or get(b_rel) is None:
        return None
    import compare_runs

    return compare_runs.compare(compare_runs.blocks(D.path(a_rel)), compare_runs.blocks(D.path(b_rel)))


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def lap_text(v) -> str:
    return "none" if v is None else f"{v:.2f}"


def paired_fig(res: dict, title: str, lo: float = 70.0, names: tuple[str, str] = ("published estimator", "v6 estimator")) -> str:
    rows = [dict(label=NAMES.get(n, n), a=(100 * r["a_3laps"], 100 * r["a_ci"][0], 100 * r["a_ci"][1]),
                 b=(100 * r["b_3laps"], 100 * r["b_ci"][0], 100 * r["b_ci"][1]), note=p_text(r["p_mcnemar"]),
                 sig=r["p_mcnemar"] < 0.05)
            for n, r in res.items()]  # fmt: skip
    lo = min(lo, 5 * int(min(min(r["a"][1], r["b"][1]) for r in rows) // 5))
    return svg.dumbbell(rows, lo=lo, hi=100, label=title, label_w=170, names=names)


def paired_table(res: dict, names: tuple[str, str] = ("Published", "v6"), flights: bool = False, lap: bool = True) -> str:
    """One row per track. ``flights``: show the number of flights (when it differs between rows) in place of the
    difference in points, and colour the second rate instead. ``lap``: lap times."""
    rows = []
    for n, r in res.items():
        d = 100 * (r["b_3laps"] - r["a_3laps"])
        cls = ("up" if d > 0 else "down") if r["p_mcnemar"] < 0.05 and abs(d) >= 0.05 else ""
        mid = ([f"{r['flights']:,}", pct(r["a_3laps"]), f'<span class="{cls}">{pct(r["b_3laps"])}</span>'] if flights else
               [pct(r["a_3laps"]), pct(r["b_3laps"]), f'<span class="{cls}">{d:+.1f}</span>'.replace("-", "−")])  # fmt: skip
        rows.append([NAMES.get(n, n)] + mid + [
            f"+{r['gained']} / −{r['lost']}", p_text(r["p_mcnemar"]), f"{pct(r['a_crash'])} → {pct(r['b_crash'])}",
            f"{pct(r['a_nocrash_fail'])} → {pct(r['b_nocrash_fail'])}",
        ] + ([f"{lap_text(r['a_lap'])} → {lap_text(r['b_lap'])} s"] if lap else []))  # fmt: skip
    head = (["Track"] + (["Flights"] if flights else []) + [f"Three laps, {names[0].lower()}", names[1]] + ([] if flights else ["Points"])
            + ["Won / lost", "McNemar", "Crashes", "Stalls"] + (["Lap time"] if lap else []))  # fmt: skip
    return table(head, rows, num=tuple(range(1, len(head))), wide=True, compact=True)


def ordered(res: dict) -> dict:
    """Blocks in the report's track order."""
    return {n: res[n] for n in BLOCKS if n in res} | {n: r for n, r in res.items() if n not in BLOCKS}


def mean_fail(d: dict) -> float:
    """Share of flights without three laps, mean over the blocks of an eval_est.py result [percent]."""
    blocks = [d["random"], *d["scenarios"].values()]
    return 100 * (1 - sum(b["frac_3_laps"] for b in blocks) / len(blocks))


def stage4(D) -> str:
    out = []
    for cond, name in (("perfect", "exact gate corners"), ("x1", "the detector noise model"), ("x2", "twice the detector noise")):
        res = paired(D, f"results/exp/stage4/base/eval_{cond}.json", f"results/exp/stage4/v6/eval_{cond}.json")
        if res is None:
            out.append(pending(f"results/exp/stage4/base|v6/eval_{cond}.json"))
            continue
        res = ordered(res)
        out.append(f"<h4>With {name}</h4>")
        out.append(fig(paired_fig(res, f"Three-lap rate, published against v6 estimator, {name}"),
                       f"<b>Three-lap rate with {name},</b> the same 2,048 flights per track for both estimators, 95% intervals. The p-value is an exact McNemar test on the flights that changed."))  # fmt: skip
        out.append(paired_table(res))
    return "".join(out)


def iterations(D) -> str:
    """The closed-loop rounds that led to the preset (noise model x1), each column the same 2,048 flights. A fourth
    round exists when the results of the round-3 preset have been moved to stage4_iter3 (after the split-S check)."""
    four = D.path("results/exp/stage4_iter3/v6/eval_x1.json").exists()
    runs = [("Published", "results/exp/stage4/base/eval_x1.json"), ("Round 1", "results/exp/stage4_iter1/v6/eval_x1.json"),
            ("Round 2", "results/exp/stage4_iter2/v6_entry/eval_x1.json")]  # fmt: skip
    runs += ([("Round 3", "results/exp/stage4_iter3/v6/eval_x1.json"), ("Round 4, v6", "results/exp/stage4/v6/eval_x1.json")] if four
             else [("Round 3, v6", "results/exp/stage4/v6/eval_x1.json")])  # fmt: skip
    data = [D.get(p) for _, p in runs]
    if not all(data):
        return pending("results/exp/stage4_iter1|stage4_iter2")

    def rate(d, b):
        return (d["random"] if b == "random" else d["scenarios"][b])["frac_3_laps"]

    rows = [[NAMES.get(b, b)] + [pct(rate(d, b)) for d in data] for b in BLOCKS]
    rows.append(["<b>Mean</b>"] + [f"<b>{pct(1 - mean_fail(d) / 100)}</b>" for d in data])
    r1 = paired(D, runs[0][1], runs[1][1])
    r2 = paired(D, runs[1][1], runs[2][1])
    hg = paired(D, runs[2][1], "results/exp/stage4_iter2/v6_entry_height/eval_x1.json")
    r3 = paired(D, runs[2][1], runs[3][1])
    f8, sl, rnd = r2["figure8"], r3["slalom"], r3["random"]
    height = ""
    if hg:
        cd, sp = hg["climb_dive"], hg["sprint_hairpin"]
        height = (f" In the same round I tried a check on gate heights for the climb and dive. There it won {cd['gained']} and lost "
                  f"{cd['lost']}, and on the hairpin track it won {sp['gained']} and lost {sp['lost']}, {p_text(sp['p_mcnemar'])}, "
                  f"so I took it out.")  # fmt: skip
    last = ""
    if four:
        r4 = paired(D, runs[3][1], runs[4][1])
        won, lost = sum(r["gained"] for r in r4.values()), sum(r["lost"] for r in r4.values())
        n = sum(r["flights"] for r in r4.values())
        last = (f"<li><b>Round 4, the split-S.</b> The repository's acrobatic track has its own policy, and I flew it last, as a "
                f"check. The preset of round 3 crashed there in the dive. Two changes came out of that, both described below under "
                f"the split-S. The course-order prior is gone, and the whole up vector of a near gate is used at the start of a "
                f"flight only. On the flat tracks the two changes win {won} flights and lose {lost} of {n:,}, which is the price of "
                f"a preset that holds on every track.</li>")  # fmt: skip
    return f"""
<p>The preset did not come out of the bench in one piece. The bench cannot say how the policy reacts to what it is shown,
and two of the fixes exist only because closed loop showed what the bench had missed.</p>
{table(["Three laps, detector noise model"] + [n for n, _ in runs], rows, num=tuple(range(1, len(runs) + 1)))}
<ol class="rounds">
<li><b>Round 1, the nine fixes from the bench.</b> Every track set improves, but on the figure-8 the new estimator loses
{r1["figure8"]["lost"]} flights that the published one had completed. The traces show one pattern. At a start in
front of G1 or G4 the estimator settles on the half-turn twin within the first frames and the drone crashes inside five
seconds. Far anchors and the fit tie-break had made the twin easier to pick.</li>
<li><b>Round 2, the entry-side prior.</b> A gate close ahead must be seen from the side the course enters it. The
figure-8 goes from {pct(f8["a_3laps"])} to {pct(f8["b_3laps"])}, {f8["gained"]} flights won and {f8["lost"]} lost.{height}</li>
<li><b>Round 3, the standstill rule.</b> On the slalom {pct(sl["a_nocrash_fail"])} of flights still ended without a
crash and without three laps. The drone hovered in front of a gate for its 30 seconds, because the gate after next was
shown in the wrong place and the policy would not fly towards it. Moving the belief on after 0.6 s of standstill brings
that share to {pct(sl["b_nocrash_fail"])} and takes the slalom from {pct(sl["a_3laps"])} to {pct(sl["b_3laps"])}, with
{sl["gained"]} flights won and {sl["lost"] or "none"} lost, and the random tracks from {pct(rnd["a_3laps"])} to {pct(rnd["b_3laps"])}.</li>
{last}
</ol>
"""


def stage4_parts(D) -> str:
    """Closed-loop cost of removing one fix, and the gain of adding them one at a time (noise model, x1)."""
    base, v6 = D.get("results/exp/stage4/base/eval_x1.json"), D.get("results/exp/stage4/v6/eval_x1.json")
    if not base or not v6:
        return pending("results/exp/stage4 ablation")
    rows = [dict(label="v6, every fix on", value=mean_fail(v6), cls="new", strong=True)]
    for f in FIX_ORDER:
        p = D.path(f"results/exp/stage4/m_{f}/eval_x1.json")
        if p.exists():
            rows.append(dict(label="without " + FIX_LABEL[f].replace("\n", " "), value=mean_fail(json.loads(p.read_text())), cls="old"))
    rows.append(dict(label="published estimator", value=mean_fail(base), cls="mute"))
    cols = [dict(label="published", value=mean_fail(base), cls="old")]
    for i, f in enumerate(FIX_ORDER[:-1], 1):
        p = D.path(f"results/exp/stage4/c{i:02d}_{f}/eval_x1.json")
        if p.exists():
            cols.append(dict(label="+ " + FIX_LABEL[f], value=mean_fail(json.loads(p.read_text())), cls="new"))
    cols.append(dict(label="+ " + FIX_LABEL[FIX_ORDER[-1]], value=mean_fail(v6), cls="new"))
    n = 2048 * 7
    added = ""
    if len(cols) == len(FIX_ORDER) + 1:  # drawn only when every step has been flown
        added = fig(svg.columns(cols, w=1000, h=340, label="Flights without three laps as fixes are added", ylab="flights without three laps", digits=2),
                    f"<b>Closed loop, fixes added one at a time.</b> Share of flights that do not complete three laps, mean over the seven track sets, {n:,} flights per column, detector noise model.", wide=True)  # fmt: skip
    trows, quiet = [], []
    for f in FIX_ORDER:
        res = paired(D, "results/exp/stage4/v6/eval_x1.json", f"results/exp/stage4/m_{f}/eval_x1.json", optional=True)
        if not res:
            continue
        net = {b: r["lost"] - r["gained"] for b, r in res.items()}  # flights that removing the fix costs
        worst = max(net, key=net.get)
        w = res[worst]
        name = FIX_LABEL[f].replace("\n", " ")
        trows.append([name[0].upper() + name[1:], f"{sum(net.values()):+d}".replace("-", "−"), NAMES[worst],
                      f"{pct(w['a_3laps'])} → {pct(w['b_3laps'])}", f"{net[worst]:+d}".replace("-", "−"), p_text(w["p_mcnemar"])])  # fmt: skip
        if all(r["p_mcnemar"] >= 0.05 for r in res.values()):
            quiet.append((f, name))
    removed = ""
    if trows:
        note = ""
        if quiet:
            names = [nm for _, nm in quiet]
            one = len(names) == 1
            abl = D.opt("tests/explore_ablation.json")
            full = abl["v6 (all fixes) | noisy"]["spell_frac"] if abl else None
            bench = abl is not None and all(abl[f"v6 without {f} | noisy"]["spell_frac"] > full for f, _ in quiet)
            note = (f"<p>Taken out alone, {' and '.join([', '.join(names[:-1]), names[-1]] if not one else names)} "
                    f"{'changes' if one else 'change'} no track set by more than chance. I kept {'it because it answers' if one else 'them because each answers'} "
                    f"a failure I saw in the traces"
                    + (f" and the bench counts fewer wrong spells with {'it' if one else 'them'}" if bench else "")
                    + f", but closed loop does not prove {'it' if one else 'them'} on these flights.</p>")  # fmt: skip
        removed = (fig(svg.hbars(rows, label="Flights without three laps with one fix removed", label_w=250, digits=2),
                       f"<b>Closed loop, one fix removed at a time.</b> Share of flights that do not complete three laps, mean over the seven track sets, {n:,} flights per bar, detector noise model. One flight is {100 / n:.3f} points.")
                   + table(["Fix removed", "Flights it costs, all track sets", "Track that loses most", "Three laps there, v6 → without", "Flights", "McNemar"],
                           trows, num=(1, 3, 4, 5), wrapfirst=True) + note)  # fmt: skip
    return ("<p>Removing one fix at a time from v6, on the same flights, shows what each is worth once the others are in place.</p>"
            + removed + added) if removed else pending("results/exp/stage4/m_*/eval_x1.json")


def stage5(D) -> str:
    res = paired(D, "results/exp/stage5/base/pooled.json", "results/exp/stage5/v6/pooled.json")
    if res is None:
        return pending("results/exp/stage5/base|v6/pooled.json")
    res = ordered(res)
    n = sum(r["flights"] for r in res.values())
    note, r, pub = "", res.get("random"), PUBLISHED["pipeline"]["synth_random"]
    if r:
        note = (f" The README gives {pub['three_laps']}% on {pub['n']:,} random-track flights for the published estimator. The first "
                f"{r['flights']:,} of those flights give {pct(r['a_3laps'])} here, with a 95% interval of {100 * r['a_ci'][0]:.1f} to "
                f"{100 * r['a_ci'][1]:.1f}.")  # fmt: skip
    return (f"<p>One level up, every frame is drawn by the project's synthetic renderer and the real detector finds the gates in "
            f"it. The frames of a flight stay on the GPU, so the {n:,} flights here ran in slices of 256.{note}</p>"
            + fig(paired_fig(res, "Three-lap rate with the real detector on rendered frames"),
                  "<b>Synthetic renderer, real detector.</b> Both estimators fly the same flights. 95% intervals, exact McNemar test.")
            + paired_table(res, flights=True))  # fmt: skip


UNREAL_TRACKS = ("slalom", "figure8", "climb_dive", "sprint_hairpin", "circuit", "clockwise")  # flown by the general policy


def unreal_blocks(D, est: str) -> dict:
    """Per-flight Unreal results of one estimator by track. A second set of flights of a track (folder suffix _more) is
    joined to the first: lap time weighted by laps, wrong-pose share by steps."""
    out = {}
    for tag in ("", "_more"):
        for block in UNREAL_TRACKS:
            d = D.opt(f"results/exp/unreal/{est}{tag}/{block}.json")
            if not d:
                continue
            pf, laps, steps = d["per_flight"], d["lap_time_s"]["n_flying_laps"], d["steps"]
            b = dict(gates=list(pf["gates"]), outcome=list(pf["outcome"]), ids=list(d["idx"]), laps=laps, steps=steps,
                     lap=d["lap_time_s"]["flying_mean"], pose_wrong=d["perception"]["next_pose_wrong_step_frac"])  # fmt: skip
            if block in out:
                o = out[block]
                n_l, n_s = o["laps"] + laps, o["steps"] + steps
                b = dict(gates=o["gates"] + b["gates"], outcome=o["outcome"] + b["outcome"], ids=o["ids"] + b["ids"], laps=n_l, steps=n_s,
                         lap=((o["lap"] or 0.0) * o["laps"] + (b["lap"] or 0.0) * laps) / n_l if n_l else None,
                         pose_wrong=(o["pose_wrong"] * o["steps"] + b["pose_wrong"] * steps) / n_s)  # fmt: skip
            out[block] = b
    return out


def unreal_paired(D):
    """Published estimator against v6 on the Unreal flights both have flown, by track; None before the first pair."""
    import compare_runs

    a, b = unreal_blocks(D, "base"), unreal_blocks(D, "v6")
    res = compare_runs.compare(a, b)
    return {n: res[n] for n in UNREAL_TRACKS if n in res} or None


def n3(r: dict, side: str) -> int:
    return round(r[side + "_3laps"] * r["flights"])


def unreal(D) -> str:
    import compare_runs

    res = unreal_paired(D)
    if not res:
        return pending("results/exp/unreal/base|v6/<track>.json")
    repro = []
    pub = paired(D, "results/published/unreal_slalom_24_flights.json", "results/exp/unreal/base/slalom.json", optional=True)
    if pub:
        r = pub["slalom"]
        diff = r["gained"] + r["lost"]
        repro.append(f"On the 24 slalom flights of the published run the published estimator completes {n3(r, 'b')} here. The "
                     f"per-flight file on the model page has {n3(r, 'a')}, "
                     + ("and the flights that fail are the same in both." if diff == 0 else
                        f"and {diff} flight{'s' if diff != 1 else ''} end{'' if diff != 1 else 's'} differently."))  # fmt: skip
    won, lost, n = sum(r["gained"] for r in res.values()), sum(r["lost"] for r in res.values()), sum(r["flights"] for r in res.values())
    a3, b3 = sum(n3(r, "a") for r in res.values()), sum(n3(r, "b") for r in res.values())
    pooled = (f"<p>Over these {n} Unreal flights the published estimator completes {a3} and v6 {b3}. v6 wins {won} flights and "
              f"loses {lost or 'none'}, {p_text(compare_runs.mcnemar_exact(won, lost))} in the exact test on the pooled flights.</p>") if len(res) > 1 or n > 24 else ""  # fmt: skip
    tm = D.get("results/exp/unreal/base/timing_slalom.json")
    slow = ""
    if tm:
        ms = tm["ms_per_step"]
        total = ms["physics"] + ms["render"] + ms["detect"] + ms["estimator_policy"]
        slow = (f"It is also the slow one. A control step of {tm['slots']} simultaneous flights takes {total:.0f} ms on this card, "
                f"{ms['render']:.0f} of them in the renderer, for 20 ms of flight, so the samples are small. ")  # fmt: skip
    vids = []
    for flight in (17, 0):
        rel = f"results/exp/video/slalom_{flight}"
        if not D.path(rel + ".mp4").exists():  # the videos are an extra: the section stands without them
            continue
        info = D.get(rel + ".json")
        a, b = info["runs"]
        vids.append(fig(D.video(rel + ".mp4", f"Slalom flight {flight} in Unreal on both estimators", rel + ".jpg"),
                        f"<b>Slalom flight {flight} in Unreal, left on the published estimator and right on v6.</b> Above is the "
                        f"pilot's view, the frame the detector gets. Below is a chase view with the true next gate in green. "
                        f"On the published estimator the drone {ue_story(a)}. On v6 it {ue_story(b)}. The first "
                        f"{info['seconds']:.0f} seconds are shown.", wide=True))  # fmt: skip
    return (f"<p>The last level is the full system. Unreal renders the frames, the fine-tuned detector finds the gates, and the "
            f"published policy flies. {slow}{' '.join(repro)}</p>"
            + fig(paired_fig(res, "Three-lap rate in Unreal", lo=40),
                  "<b>Unreal Engine frames, real detector.</b> The same randomised flights per track for both estimators. With this few flights the intervals are wide, so read the counts in the table.")
            + paired_table(res, flights=True) + pooled + "".join(vids))  # fmt: skip


def ue_story(r: dict) -> str:
    """One Unreal flight of ue_pair_video.py in words."""
    if r["crashed"]:
        return f"crashes after {r['flight_seconds']:.1f} s"
    if r["mean_speed_shown"] < 0.7:
        return f"holds still at {r['mean_speed_shown']:.1f} m/s and passes {r['gates_30s']} gates in its 30 seconds"
    return f"passes {r['gates_30s']} gates in its 30 seconds"


def split_s(D) -> str:
    """The acrobatic track, flown by its own policy and detector: the check that changed the preset (round 4)."""

    def noise(run):
        out = {}
        for c in ("perfect", "x1"):
            d = D.opt(f"results/exp/{run}/acro_est_{c}.json")
            if d is None:
                return None
            cp = d["crash_phase"]
            out[c] = dict(three=d["standard"]["frac_3_laps"], n=d["episodes"], dive=round(cp["dive"] * cp["n_crashes"]),
                          crashes=cp["n_crashes"])  # fmt: skip
        return out

    def flown(run):
        d = D.opt(f"results/exp/{run}/split_s.json")
        return None if d is None else dict(three=round(d["frac_3_laps"] * d["flights"]), n=d["flights"],
                                           crashes=round(d["crash_rate"] * d["flights"]), idx=d["idx"],
                                           outcome=d["per_flight"]["outcome"])  # fmt: skip

    def crashes(n):
        return f"{n} crash{'es' if n != 1 else ''}"

    runs = [("Published estimator", "acro/base", "unreal/base"), ("Preset of round 3", "acro_iter3/v6", "unreal_iter3/v6"),
            ("v6", "acro/v6", "unreal/v6")]  # fmt: skip
    data = [(name, noise(a), flown(u)) for name, a, u in runs]
    no_order, no_order_ue = noise("acro_iter3/m_order"), flown("unreal_iter3/v6b")
    sub = flown("unreal_iter3/t_nofull")
    if any(nz is None or ue is None for _, nz, ue in data) or not (no_order and no_order_ue and sub):
        return pending("results/exp/acro*/<run>/acro_est_*.json, results/exp/unreal*/<run>/split_s.json")
    (_, pn, pu), (_, rn, ru), (_, vn, vu) = data
    gated = noise("acro_iter3/ofl")
    unknown = (f" I do not know how the prior does the damage. Letting it act only before the first lock left "
               f"{gated['perfect']['dive']} crashes, so it is not a matter of unseating a belief in flight." if gated else "")  # fmt: skip
    rows = [[name, pct(nz["perfect"]["three"]), str(nz["perfect"]["dive"]), pct(nz["x1"]["three"]), str(nz["x1"]["dive"]),
             f"{ue['three']} of {ue['n']}", str(ue["crashes"])] for name, nz, ue in data]  # fmt: skip
    x1 = paired(D, "results/exp/acro/base/acro_est_x1.json", "results/exp/acro/v6/acro_est_x1.json", optional=True)["split_s"]
    pub = paired(D, "results/published/unreal_split_s_24_flights.json", "results/exp/unreal/base/split_s.json", optional=True)
    same = ""
    if pub and pub["split_s"]["gained"] + pub["split_s"]["lost"] == 0:
        same = (f" The published estimator's {pu['three']} of {pu['n']} in Unreal is the published number, and the flight that "
                f"fails is the same one.")  # fmt: skip
    flat = paired(D, "results/exp/stage4_iter3/v6/eval_x1.json", "results/exp/stage4_iter3/m_order/eval_x1.json", optional=True)
    flat_txt = ""
    if flat:
        cost, n_flat = sum(r["lost"] - r["gained"] for r in flat.values()), sum(r["flights"] for r in flat.values())
        chance = " and changed no track by more than chance" if all(r["p_mcnemar"] >= 0.05 for r in flat.values()) else ""
        flat_txt = f" On the flat tracks the same prior was worth {cost} flights of {n_flat:,}{chance}."
    pattern = ""
    cr = D.opt("results/exp/unreal_iter3/split_s_crashes.json")
    if cr:
        all_c = cr["v6"] + cr["v6b"]
        dive = [r for r in all_c if r["target"] == "G2" and r["outcome"] == "ground" and r["wrong_index_last_half_s"] < 0.5
                and r["pose_wrong_last_half_s"] > 0.5]  # fmt: skip
        if dive:
            lo, hi = min(r["s_since_pass"] for r in dive), max(r["s_since_pass"] for r in dive)
            pattern = (f" The flight records show one pattern in {len(dive)} of these {len(all_c)} crashes. The drone hits the "
                       f"floor {lo:.1f} to {hi:.1f} s after the high gate, with the right gate named as next but shown in the "
                       f"wrong place.")  # fmt: skip
    held = sum(1 for i, o in zip(ru["idx"], ru["outcome"]) if i in set(sub["idx"]) and o > 0)
    sub_txt = (f"With that part switched off, the {sub['n']} flights that had held {held} of the crashes "
               + ("all completed." if sub["crashes"] == 0 and sub["three"] == sub["n"] else
                  f"gave {sub['three']} completed and {crashes(sub['crashes'])}."))  # fmt: skip
    return f"""
<p>The repository has one more track, with its own policy and its own detector fine-tune. On the split-S the drone
passes a high gate, rolls inverted and pulls through to a low gate 3.5 m below that faces the other way. I built the
fixes on the six flat tracks and flew the split-S last, as a check. The preset of round 3 did not pass it. v6 is what
that preset became.</p>
{table(["Estimator", "Noise model, exact corners", "Crashes in the dive", "Noise model, detector noise", "Crashes in the dive", "Unreal, three laps", "Unreal, crashes"],
       rows, num=(1, 2, 3, 4, 5, 6), wrapfirst=True)}
<p>The noise-model columns are {pn["x1"]["n"]:,} flights each, on the same episodes.{same} The preset of round 3 had two
faults here, and each showed at one level only.</p>
<h4>A prior that cost crashes in the dive</h4>
<p>At the noise-model level the preset of round 3 crashed in the dive {rn["perfect"]["dive"]} times with exact corners,
against {pn["perfect"]["dive"]}. Taking the fixes out one at a time on this track pointed at the course-order prior,
which preferred matchings that name the gates in view as the next gate and the one after it. Without it the count fell
to {no_order["perfect"]["dive"]}.{unknown}{flat_txt} I took it out.</p>
<h4>A tilt measured from a gate too close</h4>
<p>In Unreal the preset of round 3 had {crashes(ru["crashes"])} in {ru["n"]} flights, against {pu["crashes"]}, and
without the prior it still had {no_order_ue["crashes"]}.{pattern} I traced it to the fast tilt fix. That fix took the
whole up vector from any gate nearer than 1.5 m, and a gate the drone is flying through at arm's length is the worst one
to measure. {sub_txt} The fix was meant for the start of a flight, so v6 uses the whole up vector for the first 20
tilt measurements only.</p>
<p>With both changes v6 completes {vu["three"]} of {vu["n"]} Unreal flights with {crashes(vu["crashes"])}, and the
published estimator {pu["three"]} with {crashes(pu["crashes"])}. At the noise-model level with detector noise v6 wins
{x1["gained"]} flights and loses {x1["lost"]}, {p_text(x1["p_mcnemar"])}.</p>
"""


def replays(D) -> str:
    """One traced episode per track, flown on both estimators (scripts/diag_belief.py traces, report/make_replay.py)."""
    out = []
    for key, name in (("figure8", "figure-8"), ("slalom", "slalom")):
        rp = D.get(f"results/exp/replay/replay_{key}_x1.json")
        if not rp:
            continue
        a, b = rp["panels"]
        end_a = f"{a['outcome']} after {a['seconds']:.1f} s and {a['gates']} gates" if a["crashed"] else f"{a['gates']} gates in 30 s"
        out.append(fig(svg.replay(rp, f"replay-{key}"),
                       f"<b>One {name} flight in closed loop, the same start and the same random seed for both estimators.</b> On the "
                       f"published estimator the drone {end_a}. On v6 it flies the full 30 seconds and passes {b['gates']} gates. "
                       f"The first {b['seconds']:.0f} seconds are shown.", wide=True))  # fmt: skip
    if not out:
        return pending("results/exp/replay/replay_*_x1.json")
    return ("<p>What that looks like in one flight. Here the drone follows what it is shown, unlike in the bench replay "
            "above.</p>" + "".join(out))


def remaining(D) -> str:
    """What still fails under v6 and why: the ambiguity of congruent legs, and what a known start gate would buy."""
    tracks = D.get("report/data/tracks.json")
    cd = D.get("results/exp/diag/climb_dive_x1_v6_stats.json")
    sl = D.get("results/exp/diag/slalom_x1_v6_stats.json")
    if not (tracks and cd and sl):
        return pending("results/exp/diag/*_x1_v6_stats.json")
    legs = [(1, 2, "a"), (2, 3, "a"), (4, 5, "a"), (5, 0, "a"), (0, 1, "b"), (3, 4, "b")]
    maps = ('<div class="grid2">' + svg.track_map(tracks["climb_dive"], w=380, h=270, title="Climb and dive", heights=True, pad=2.3, label_side=-1.0,
                                                   show_path=False, legs=legs)
            + svg.track_map(tracks["slalom"], w=380, h=270, title="Slalom", pad=1.6, show_path=False,
                            legs=[(2, 3, "a"), (5, 0, "a"), (3, 4, "b"), (4, 5, "b")]) + "</div>")  # fmt: skip
    two = cd["gates_before_first_wrong"].get("2", 0)
    crashes = cd["failed"] - cd["outcome"].get("time_limit", 0)
    known = paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6/eval_x1_known.json")
    known_txt = pending("results/exp/stage4/v6/eval_x1_known.json")
    if known:
        known = ordered(known)
        known_txt = (fig(paired_fig(known, "Three-lap rate of v6 with and without the start gate announced", names=("v6", "v6, first gate announced")),
                         "<b>What an announced start gate would add,</b> detector noise model, the same 2,048 flights per track. This changes the contract, because the pipeline is told which gate comes first.")
                     + paired_table(known, names=("v6", "v6, first gate announced"), lap=False))  # fmt: skip
    bk, vk = D.get("results/exp/stage4/base/eval_x1_known.json"), D.get("results/exp/stage4/v6/eval_x1_known.json")
    if known and bk and vk:
        cdk = known["climb_dive"]
        known_txt += (f"<p>The climb and dive goes from {pct(cdk['a_3laps'])} to {pct(cdk['b_3laps'])}, and every track set is at "
                      f"{pct(min(r['b_3laps'] for r in known.values()))} or better. The start gate alone does not do this. Given the "
                      f"same fact, the published estimator still loses {mean_fail(bk):.1f}% of the flights on average over the seven "
                      f"track sets, against {mean_fail(vk):.1f}% for v6.</p>")  # fmt: skip
    return f"""
<p>The climb and dive is the track with the most failures left. I traced a separate run of {cd["flights"]:,} flights
there on v6 with detector noise. {cd["failed"]} fail, and almost all of them the same way. {two} go wrong right after the
second gate, and {cd["crashes_with_pose_wrong_before"]} of {crashes} crashes follow a wrong next gate. The cause is in
the track.</p>
{fig(maps, "<b>Legs that look alike.</b> Legs drawn in the same colour have the same shape in plan. The next gate is the same distance ahead, the same distance to the side and turned by the same angle. On the climb and dive the four blue corner legs differ only in how much the course climbs, by 0.6, 0.35, 0.0 and -0.2 m, and every gate is shifted by up to 0.3 m along each axis per flight.", wide=True)}
<p>A drone that starts in front of G2 sees G2 and G3. Those two gates fit the leg G2 to G3 and the leg G3 to G4 equally
well. The two readings disagree about the third gate. One says it is round the corner, the other says it is 4.5 m
straight on. The third gate does not come into view until the drone is through the second one, so the estimator has to
guess, and when it guesses wrong the policy flies straight on and the corner gate leaves the picture before the estimator
can change its mind. The slalom has the same trap on its two long legs.</p>
<p>No rule in the estimator can fix this. The camera does not have the information. What would is one more fact given
before the flight, the number of the first gate. The repository has that option, <code>--known-start</code>.</p>
{known_txt}
"""


def results(D) -> str:
    return f"""
<p class="lede">The same published policy flies the same flights twice, once on the published estimator and once on v6.
Each flight is paired with itself, so the comparison counts the flights that changed and tests whether that count could
be chance.</p>
<p>In the tables a stall is a flight that neither crashes nor completes three laps in its 30 seconds.</p>
<h3>Noise-model level</h3>
{stage4(D)}
{replays(D)}
<h3>{"Four" if D.path("results/exp/stage4_iter3/v6/eval_x1.json").exists() else "Three"} rounds in closed loop</h3>
{iterations(D)}
<h3>Which fixes earn their place in closed loop</h3>
{stage4_parts(D)}
<h3>Real detector on rendered frames</h3>
{stage5(D)}
<h3>Unreal</h3>
{unreal(D)}
<h3>The split-S, the check that changed the preset</h3>
{split_s(D)}
<h3>What still fails</h3>
{remaining(D)}
"""


def repo_changes(D) -> str:
    return f"""
<p class="lede">Besides the estimator, the work left a few repairs and tools in the repository. None of them changes a
published number.</p>
{table(["File", "Change", "Why"], [
    ["<code>README.md</code>", "Run steps 3 and 5 use the options <code>eval_student.py</code> has today.", "The commands as written stopped with an argument error."],
    ["<code>fpv/perception/imu.py</code>, <code>fpv/env_est.py</code>", "<code>imu_reset_masked</code> takes the IMU configuration.", "After an episode reset the IMU biases were drawn from the default configuration, whatever configuration the environment had. With default settings the two are the same, so no result moves."],
    ["<code>fpv/render_airsim.py</code>", "Scratch files go to the system's temporary folder.", "The path was fixed to <code>/tmp</code>. On a shared machine the temporary folder has to be configurable."],
    ["<code>scripts/eval_est.py</code>, <code>acro_est.py</code>", "Store the outcome of every flight.", "Paired tests need flight-by-flight results."],
    ["<code>scripts/compare_runs.py</code>", "New. Paired comparison of two evaluations with an exact McNemar test.", "The tables in this report."],
    ["<code>scripts/diag_belief.py</code>, <code>diag_belief_plot.py</code>", "New. Record and draw what the estimator believed in failed flights. They can fly the evaluation's own flights and keep those one estimator loses against the other.", "The diagnosis above."],
    ["<code>scripts/pool_stage5.py</code>", "New. Pools sliced synthetic-renderer evaluations.", "2,048 flights at once need 58 GB of GPU memory."],
    ["<code>scripts/check_size_range.py</code>", "New. Measures the range error of the two size-based estimates over the image.", "Cause 1 above, and the numbers quoted in the code."],
    ["<code>scripts/stage6_unreal.py</code>, <code>check_estimator_sweep.py</code>", "<code>--est</code> accepts a preset and overrides.", "Run a published checkpoint on v6 without editing code."],
    ["<code>scripts/train_est.py</code>", "<code>--est</code> takes a preset of the estimator.", "Retrain a policy on v6 with the published recipe."],
    ["<code>requirements-sim.txt</code>", "New. The package versions this reproduction ran on.", "The README installs whatever versions are current on the day."],
    ["<code>tests/</code>", f"New. Kinematic bench and {test_count()} tests.", "The repository had check scripts run by hand and no test suite."],
], wrapfirst=True)}
{callout("<p>In single precision on the RTX 4090 the closed-form gate pose is not exact to the last digit for near gates, and a few exact views are flagged as unusable. On a CPU it is exact. The geometry test therefore accepts a median error under 2 mm and a maximum under 1 cm. With detector noise on the corners I found no difference between the two.</p>", "", "One difference between machines")}
<p>All of it is in the commits on top of <code>1e63a62</code>.</p>
"""


def incident(D) -> str:
    return f"""
<p class="lede">On the first evening one of the two graphics cards dropped off the PCI bus under my load, and the reboot
that should have cleared it hung. The server was unreachable for 14 hours, until someone power-cycled it the next
morning. The same card has dropped three more times since, while none of my jobs ran. This section is the account
of that.</p>
<ul class="timeline">
<li><time>Aug 20 to Nov 5</time>The kernel log holds 14 earlier entries of the same fault on the same card, <code>NVRM: Xid 79, GPU has fallen off the bus</code> at PCI address 42:00. They predate this work.</li>
<li><time>Nov 22, afternoon</time>I ran jobs on both cards at once.</li>
<li class="bad"><time>Nov 22, 16:27:56</time>Xid 79 on card 1. After it, CUDA failed to initialise on both cards.</li>
<li class="bad"><time>The next 28 minutes</time>My two queued jobs did not stop. JAX fell back to the CPU without an error, and the jobs held about 25 cores of a machine other people share until I noticed and killed them.</li>
<li><time>18:56</time>With the owner's approval I ran <code>sudo systemctl reboot</code>. The machine answered pings afterwards but no port opened again. It had hung on the way down or on the way up.</li>
<li><time>Nov 23, 09:00</time>Power cycle on site. Both cards are listed again and the kernel log shows no new fault.</li>
<li><time>Nov 23, morning</time>Three web servers of other projects had been started by hand and did not come back with the machine. The owner asked me to start them again. I did, with the settings their own scripts and logs showed, and checked that each one answers.</li>
<li class="bad"><time>Nov 24, 01:41 and 23:52</time>Xid 79 on card 1 twice, with no job of mine on the machine. My last GPU job had ended at 17:06 on Nov 23. The server was restarted at 10:04 in between.</li>
<li class="bad"><time>Nov 30, 01:22</time>Xid 79 on card 1, three and a half days after a restart on Nov 26. CUDA fails on both cards until the next reboot.</li>
</ul>
<h3>What I changed afterwards</h3>
<ul>
<li>Every job now goes through one wrapper, <code>bin/job</code>. It uses card 0 only and takes a lock, so jobs run one at a time.</li>
<li>Before a job starts, the wrapper checks that <code>nvidia-smi</code> reports no lost device and that CUDA initialises. If not, the job does not start.</li>
<li><code>JAX_PLATFORMS=cuda,cpu</code> makes JAX raise an error when it cannot open the GPU. A job can no longer drift to the CPU.</li>
<li>Queues stop at the first slice that fails.</li>
<li>Jobs run at a lower priority than other people's work.</li>
</ul>
{callout("<p>Card 1 has logged the same fault 18 times between Aug 20 and Nov 30. A restart does not cure it. The card failed again 14 hours after the restart of Nov 24 and three and a half days after the one of Nov 26. In 15 of the 18 the driver marked card 0 as needing a reboot too, so one faulty card takes both out of service. I would have it reseated and its power cabling checked, or replaced, before anyone relies on the machine for a long run. I did not use it again. On the morning of Nov 23 another user's job was running on it.</p>", "warn", "For whoever maintains the machine")}
"""


def appendix(D) -> str:
    return """
<h3>Run the estimator tests</h3>
<pre><code>cd fpv-racing
python -m pytest tests -q          <span class="c"># CPU, no simulator, under a minute</span></code></pre>
<h3>Evaluate a published checkpoint on the v6 estimator</h3>
<pre><code>P=runs/percep/policy/train/est_rand_v5/ckpt_latest.pkl
E=runs/exp/stage4
<span class="c"># noise-model level, 2,048 flights per track, published estimator and v6</span>
python scripts/eval_est.py --policy $P --conditions perfect,x1 --out $E/base
python scripts/eval_est.py --policy $P --conditions perfect,x1 --out $E/v6 --est v6
python scripts/compare_runs.py $E/base/eval_x1.json $E/v6/eval_x1.json \\
    --label-a published --label-b v6
<span class="c"># one option at a time, or the preset with one option off</span>
python scripts/eval_est.py --policy $P --conditions x1 --out $E/range --est size_range=angular
python scripts/eval_est.py --policy $P --conditions x1 --out $E/no_tilt --est v6 tilt_fast=False</code></pre>
<h3>The same with the real detector</h3>
<pre><code><span class="c"># synthetic renderer: 256 flights per call fit a 24 GB card, then pool the slices</span>
S=runs/exp/stage5/v6
python scripts/eval_stage5.py run --block random --idx 0:256 --name a0 --out $S --rec-dir $S/rec --est v6
python scripts/pool_stage5.py $S
<span class="c"># Unreal, four instances on one card</span>
UE='{"gpus":[0],"instances_per_gpu":4,"look":"stock"}'
python scripts/stage6_unreal.py fly --ue "$UE" --detector runs/percep/stage6/det_ft/B_all/ckpt_best.pkl \\
    --block slalom --idx 0:24 --out runs/exp/unreal/v6 --est v6
python scripts/compare_runs.py runs/exp/unreal/base/slalom.json runs/exp/unreal/v6/slalom.json</code></pre>
<h3>Record what the estimator believes in failed flights</h3>
<pre><code>B=runs/diag/belief/figure8_perfect
python scripts/diag_belief.py --policy $P --block figure8 --cond perfect --out $B.npz
python scripts/diag_belief_plot.py $B.npz --out $B</code></pre>
<h3>Where things are</h3>
"""  # the file table is appended by content.sections

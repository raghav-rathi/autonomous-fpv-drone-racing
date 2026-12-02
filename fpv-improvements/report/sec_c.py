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
        d = 0.0 if abs(d) < 0.05 else d  # no "−0.0"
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
        which = f"The same {r['flights']:,} flights" if r["flights"] == pub["n"] else f"The first {r['flights']:,} of those flights"
        note = (f" The README gives {pub['three_laps']}% on {pub['n']:,} random-track flights for the published estimator. {which} "
                f"give {pct(r['a_3laps'])} here, with a 95% interval of {100 * r['a_ci'][0]:.1f} to {100 * r['a_ci'][1]:.1f}.")  # fmt: skip
    named = [res[t] for t in BLOCKS if t != "random" and t in res]
    if len(named) == len(BLOCKS) - 1:
        import compare_runs

        pm, per = PUBLISHED["pipeline"]["synth_named"], named[0]["flights"]
        won, lost = sum(t["gained"] for t in named), sum(t["lost"] for t in named)
        note += (f" On the six named tracks, the first {per:,} flights of each, the published estimator completes "
                 f"{pct(sum(t['a_3laps'] for t in named) / len(named))} on average, where the README has a mean of {pm['mean']}% "
                 f"over {pm['n']:,} per track, and v6 {pct(sum(t['b_3laps'] for t in named) / len(named))}. On those flights v6 "
                 f"wins {won} and loses {lost}, {p_text(compare_runs.mcnemar_exact(won, lost))}.")  # fmt: skip
    return (f"<p>One level up, every frame is drawn by the project's synthetic renderer and the real detector finds the gates in "
            f"it. The frames of a flight stay on the GPU, so the {n:,} flights here ran in slices of 256.{note}</p>"
            + fig(paired_fig(res, "Three-lap rate with the real detector on rendered frames"),
                  "<b>Synthetic renderer, real detector.</b> Both estimators fly the same flights. 95% intervals, exact McNemar test.")
            + paired_table(res, flights=True))  # fmt: skip


UNREAL_TRACKS = ("slalom", "figure8", "climb_dive", "sprint_hairpin", "circuit", "clockwise")  # flown by the general policy


def unreal_blocks(D, est: str, tracks: tuple[str, ...] = UNREAL_TRACKS) -> dict:
    """Per-flight Unreal results of one estimator by track. Further sets of flights of a track (folder suffixes _more and
    _big) are joined to the first: lap time weighted by laps, wrong-pose share by steps. A flight is (batch, index), so
    sets drawn from batches of different sizes stay apart."""
    out = {}
    for tag in ("", "_more", "_big"):
        for block in tracks:
            d = D.opt(f"results/exp/unreal/{est}{tag}/{block}.json")
            if not d:
                continue
            pf, laps, steps = d["per_flight"], d["lap_time_s"]["n_flying_laps"], d["steps"]
            b = dict(gates=list(pf["gates"]), outcome=list(pf["outcome"]), ids=[(d["batch"], i) for i in d["idx"]], laps=laps,
                     steps=steps, lap=d["lap_time_s"]["flying_mean"], pose_wrong=d["perception"]["next_pose_wrong_step_frac"])  # fmt: skip
            if block in out:
                o = out[block]
                n_l, n_s = o["laps"] + laps, o["steps"] + steps
                b = dict(gates=o["gates"] + b["gates"], outcome=o["outcome"] + b["outcome"], ids=o["ids"] + b["ids"], laps=n_l, steps=n_s,
                         lap=((o["lap"] or 0.0) * o["laps"] + (b["lap"] or 0.0) * laps) / n_l if n_l else None,
                         pose_wrong=(o["pose_wrong"] * o["steps"] + b["pose_wrong"] * steps) / n_s)  # fmt: skip
            out[block] = b
    return out


def unreal_paired(D, a: str = "base", b: str = "v6", tracks: tuple[str, ...] = UNREAL_TRACKS):
    """Two Unreal runs (default: published estimator against v6) on the flights both have flown, by track; None before
    the first pair."""
    import compare_runs

    res = compare_runs.compare(unreal_blocks(D, a, tracks), unreal_blocks(D, b, tracks))
    return {n: res[n] for n in tracks if n in res} or None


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
    small = max(r["flights"] for r in res.values()) < 100
    tm = D.get("results/exp/unreal/base/timing_slalom.json")
    slow = ""
    if tm:
        ms = tm["ms_per_step"]
        total = ms["physics"] + ms["render"] + ms["detect"] + ms["estimator_policy"]
        slow = (f"It is also the slow one. A control step of {tm['slots']} simultaneous flights takes {total:.0f} ms on this card, "
                f"{ms['render']:.0f} of them in the renderer, for 20 ms of flight{', so the samples are small' if small else ''}. ")  # fmt: skip
    vids = video_figs(D)
    return (f"<p>The last level is the full system. Unreal renders the frames, the fine-tuned detector finds the gates, and the "
            f"published policy flies. {slow}{' '.join(repro)}</p>"
            + fig(paired_fig(res, "Three-lap rate in Unreal", lo=40),
                  "<b>Unreal Engine frames, real detector.</b> The same randomised flights per track for both estimators."
                  + (" With this few flights the intervals are wide, so read the counts in the table." if small else " 95% intervals, exact McNemar test."))
            + paired_table(res, flights=True) + pooled + "".join(vids))  # fmt: skip


VIDEOS = (("figure8", 0), ("split_s", 13), ("slalom", 0), ("slalom", 17))  # server/ue_pair_video.py, results/exp/video/
VIDEO_NAME = {"figure8": "Figure-8", "slalom": "Slalom", "split_s": "Split-S"}
ENDS = {1: "crashes into a gate", 2: "hits the ground", 3: "leaves the arena"}  # outcome codes of the per-flight results


def video_figs(D) -> list[str]:
    """One flight on both estimators in Unreal, per video of server/ue_pair_video.py. The videos are an extra: the
    sections that show them stand without them."""
    out = []
    for block, flight in VIDEOS:
        rel = f"results/exp/video/{block}_{flight}"
        if not D.path(rel + ".mp4").exists():
            continue
        info = D.get(rel + ".json")
        a, b = (dict(r, end=_video_end(D, block, flight, r)) for r in info["runs"])
        own = ", flown by its own policy," if block == "split_s" else ","
        out.append(fig(D.video(rel + ".mp4", f"{VIDEO_NAME[block]} flight {flight} in Unreal on both estimators", rel + ".jpg"),
                       f"<b>{VIDEO_NAME[block]} flight {flight} in Unreal{own} published estimator on the left and v6 on the "
                       f"right.</b> The top row is the pilot's view, the frame the detector gets. The bottom row is a chase view "
                       f"with the true next gate in green. On the published estimator the drone {ue_story(a)}. On v6 it "
                       f"{ue_story(b)}. The first {info['seconds']:.0f} seconds are shown.", wide=True))  # fmt: skip
    return out


def _video_end(D, block: str, flight: int, run: dict) -> str:
    """How the flight of a video ended, from the per-flight Unreal results of the same run."""
    d = D.opt(f"results/exp/unreal/{run['folder'].rsplit('/', 1)[-1]}/{block}.json")
    if d and flight in d["idx"]:
        return ENDS.get(d["per_flight"]["outcome"][d["idx"].index(flight)], "crashes")
    return "crashes"


def ue_story(r: dict) -> str:
    """One Unreal flight of ue_pair_video.py in words. ``end``: how a crashed flight ended."""
    if r["crashed"]:
        return f"{r.get('end', 'crashes')} after {r['flight_seconds']:.1f} s"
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
    how = ""
    pr, ls = D.opt("results/exp/diag_acro/split_s_perfect_pair.json"), D.opt("results/exp/diag_acro/split_s_perfect_order_lost_stats.json")
    if pr and ls:
        r = pr["lost_by_b"]  # the flights v6 with the prior ("order") loses against v6
        o, v = r["order"], r["v6"]
        g1 = {k.split("->")[1]: c for k, c in o["start"].items() if k.startswith("G1->")}  # G1, the high gate
        named = " or ".join(", ".join(sorted(g1)).rsplit(", ", 1))
        v6_g1 = sum(c for k, c in v["start"].items() if k.startswith("G1->"))
        how = (f"Traces of the same {pr['flights']:,} flights on v6 with and without the prior show where it does the damage. "
               f"With the prior v6 loses {r['n']} flights it otherwise completes. {o['one_gate_start_at'].get('G1', 0)} of them start "
               f"in front of the high gate, G1, with that gate alone in view. A single gate fits any place in the "
               f"list. Without the prior v6 names it G1{'' if v6_g1 == 0 else f' in all but {v6_g1}'}. With it, that gate is named "
               f"{named}. The drone goes through it at {o['pass1_s']:.1f} s and pulls into the dive on a wrong belief, and "
               f"{o['never_right']} of these flights end before the belief is put right, at a median of {o['end_s'][1]:.1f} s, "
               f"{ls['outcome'].get('gate_crash', 0)} of them in a gate.")  # fmt: skip
        if gated:
            how += (f" Letting the prior act only before the first lock had left {gated['perfect']['dive']} crashes, which fits. The "
                    f"damage is done at the first lock.")  # fmt: skip
    elif gated:
        how = (f"I do not know how the prior does the damage. Letting it act only before the first lock left "
               f"{gated['perfect']['dive']} crashes, so it is not a matter of unseating a belief in flight.")  # fmt: skip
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
    big_txt = ""
    big, bb = (paired(D, "results/exp/unreal/base_big/split_s.json", "results/exp/unreal/v6_big/split_s.json", optional=True),
               D.opt("results/exp/unreal/v6_big/split_s.json"))  # fmt: skip
    if big and bb:
        r = big["split_s"]
        big_txt = (f"<p>On {r['flights']} more split-S flights in Unreal, drawn from a batch of {bb['batch']} so that they are other "
                   f"flights than the published ones, v6 completes {n3(r, 'b')} and the published estimator {n3(r, 'a')}. v6 wins "
                   f"{r['gained']} and loses {r['lost']}, {p_text(r['p_mcnemar'])}.</p>")  # fmt: skip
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
to {no_order["perfect"]["dive"]}.{flat_txt} I took it out.</p>
{f"<p>{how}</p>" if how else ""}
<h4>A tilt measured from a gate too close</h4>
<p>In Unreal the preset of round 3 had {crashes(ru["crashes"])} in {ru["n"]} flights, against {pu["crashes"]}, and
without the prior it still had {no_order_ue["crashes"]}.{pattern} I traced it to the fast tilt fix. That fix took the
whole up vector from any gate nearer than 1.5 m, and a gate the drone is flying through at arm's length is the worst one
to measure. {sub_txt} The fix was meant for the start of a flight, so v6 uses the whole up vector for the first 20
tilt measurements only.</p>
<p>With both changes v6 completes {vu["three"]} of {vu["n"]} Unreal flights with {crashes(vu["crashes"])}, and the
published estimator {pu["three"]} with {crashes(pu["crashes"])}. At the noise-model level with detector noise v6 wins
{x1["gained"]} flights and loses {x1["lost"]}, {p_text(x1["p_mcnemar"])}.</p>
{big_txt}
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
<p>No rule in the estimator can make the first guess right. The camera does not have the information. What would is
one more fact given before the flight, the number of the first gate. The repository has that option,
<code>--known-start</code>.</p>
{known_txt}
{lost_traced(D)}
{faster_relock(D)}
"""


def lost_traced(D) -> str:
    """The flights v6 loses against the published estimator at x1, traced again (server/diag_lost.sh)."""
    lp = [D.opt(f"results/exp/diag_lost/{b}_x1_pair.json") for b in ("random", "layouts")]
    cd = D.opt("results/exp/diag_lost/climb_dive_x1_v6_lost_stats.json")
    if not all(lp):
        return ""

    def tot(direction: str, who: str, key: str) -> int:
        return sum(p[direction][who][key] for p in lp)

    def one_ahead(start: dict) -> int:
        return sum(c for k, c in start.items() if (int(k.split("->")[1][1:]) - int(k.split("->")[0][1:])) % 6 == 1)

    lost, lay = sum(p["lost_by_b"]["n"] for p in lp), lp[1]["lost_by_b"]
    ahead = sum(one_ahead(p["lost_by_b"]["v6"]["start"]) for p in lp)
    won, lay_a = sum(p["lost_by_a"]["n"] for p in lp), lp[1]["lost_by_a"]
    v_right = "puts every one right" if tot("lost_by_a", "v6", "never_right") == 0 else \
        f"puts all but {tot('lost_by_a', 'v6', 'never_right')} right"  # fmt: skip
    sheet = ""
    if cd and D.path("results/exp/diag_lost/climb_dive_x1_v6_lost_sheet.png").exists():
        sheet = fig(D.image("results/exp/diag_lost/climb_dive_x1_v6_lost_sheet.png", "Climb-and-dive flights v6 loses, top view"),
                    f"<b>Twenty of the {cd['failed']} climb-and-dive flights v6 loses, top view, detector noise model.</b> Drawn "
                    f"as the sheets above. The path is grey where the belief is right, orange where the estimator names the "
                    f"wrong list gate but shows it in the right place, and red where it shows the next gate somewhere else. A "
                    f"red cross is the crash. Click to enlarge.", wide=True)  # fmt: skip
    cd_txt = (f" {cd['failed']} of the {lost} are on the climb and dive, and v6 starts "
              f"{round(cd['index_wrong_at_start_failed'] * cd['failed'])} of those wrong.") if cd else ""  # fmt: skip
    return f"""
<h4>The flights v6 loses</h4>
<p>The paired tables count {lost} flights that v6 loses and the published estimator completes. I flew those flights
again with belief traces, and they look alike. v6 starts {tot("lost_by_b", "v6", "wrong_at_start")} of them with the
wrong next gate, and in {ahead} of those it shows the gate after the one in front. The first legs fit that belief as well
as the true one, so the drone gets through the first gates on it. {tot("lost_by_b", "v6", "never_right")} of these
flights end before v6 puts the index right, on the named tracks at a median of {lay["v6"]["end_s"][1]:.1f} s. The
published estimator starts {tot("lost_by_b", "base", "wrong_at_start")} of the same flights wrong as well and completes
all of them.{cd_txt}</p>
{sheet}
<p>For scale, the published estimator loses {won:,} flights that v6 completes. It starts
{tot("lost_by_a", "base", "wrong_at_start"):,} of them wrong, and {tot("lost_by_a", "base", "never_right"):,} of those end
before it puts the index right. v6 starts {tot("lost_by_a", "v6", "wrong_at_start")} of the same flights wrong and
{v_right}, on the named tracks at a median of {lay_a["v6"]["right_again_s"][1]:.1f} s.</p>
"""


def faster_relock(D) -> str:
    """v6 with half the relock evidence (reloc_evidence 5 instead of 10) against v6, the same flights."""
    import compare_runs

    ev = paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6_ev5/eval_x1.json", optional=True)
    ea = {c: paired(D, f"results/exp/acro/v6/acro_est_{c}.json", f"results/exp/acro/v6_ev5/acro_est_{c}.json", optional=True)
          for c in ("x1", "perfect")}  # fmt: skip
    if not ev or not all(ea.values()):
        return ""
    ev = ordered(ev)
    cd, sx = ev["climb_dive"], ea["x1"]["split_s"]
    won, lost = sum(r["gained"] for r in ev.values()), sum(r["lost"] for r in ev.values())
    worse = [n for n, r in ev.items() if r["lost"] > r["gained"] and r["p_mcnemar"] < 0.05] + \
        [c for c, r in ea.items() if r["split_s"]["lost"] > r["split_s"]["gained"] and r["split_s"]["p_mcnemar"] < 0.05]  # fmt: skip
    rows = ev | {"Split-S, detector noise": sx, "Split-S, exact corners": ea["perfect"]["split_s"]}
    return f"""
<h4>Changing its mind sooner</h4>
<p>The first guess cannot be made right without more information, but v6 can give up a wrong belief sooner. Halving the
evidence a relock needs, <code>reloc_evidence</code> 5 instead of 10, does that. On the climb and dive it wins
{cd["gained"]} flights and loses {cd["lost"]}, {p_text(cd["p_mcnemar"])}. Over the seven track sets it wins {won} and
loses {lost}, {p_text(compare_runs.mcnemar_exact(won, lost))}, and on the split-S with detector noise it wins
{sx["gained"]} and loses {sx["lost"]}. {"No track set gets worse by more than chance." if not worse else
"It loses flights beyond chance on " + ", ".join(NAMES.get(n, n).lower() for n in worse) + "."}</p>
{paired_table(rows, names=("v6", "v6, faster relock"), lap=False)}
<p>I left the preset as it is, because every other run in this report used it, and the Unreal runs have not seen the
faster relock. <code>--est v6 reloc_evidence=5.0</code> turns it on.</p>
"""


def _pool(res: dict) -> dict:
    """A paired comparison pooled over its blocks."""
    import compare_runs

    g, l = sum(r["gained"] for r in res.values()), sum(r["lost"] for r in res.values())
    return dict(flights=sum(r["flights"] for r in res.values()), a=sum(n3(r, "a") for r in res.values()),
                b=sum(n3(r, "b") for r in res.values()), gained=g, lost=l, p=compare_runs.mcnemar_exact(g, l))  # fmt: skip


def retrained_levels(D, pol: str = "p6") -> list[tuple[str, dict, dict]]:
    """(level, published system against the retrained policy, published policy on v6 against the retrained policy),
    pooled over the blocks of each level, for every level the retrained policies have flown."""
    out = []

    def add(label, bp, vp):
        if bp and vp:
            out.append((label, _pool(bp), _pool(vp)))

    for c, label in (("perfect", "Noise model, exact corners"), ("x1", "Noise model, detector noise"), ("x2", "Noise model, twice the noise")):
        add(label, paired(D, f"results/exp/stage4/base/eval_{c}.json", f"results/exp/stage4/{pol}/eval_{c}.json", optional=True),
            paired(D, f"results/exp/stage4/v6/eval_{c}.json", f"results/exp/stage4/{pol}/eval_{c}.json", optional=True))  # fmt: skip
    add("Synthetic renderer, random tracks",
        paired(D, "results/exp/stage5/base/pooled.json", f"results/exp/stage5/{pol}/pooled.json", optional=True),
        paired(D, "results/exp/stage5/v6/pooled.json", f"results/exp/stage5/{pol}/pooled.json", optional=True))  # fmt: skip
    for t in UNREAL_TRACKS:
        add(f"Unreal, {NAMES[t].lower()}", unreal_paired(D, "base", pol, (t,)), unreal_paired(D, "v6", pol, (t,)))
    for c, label in (("perfect", "Split-S, exact corners"), ("x1", "Split-S, detector noise")):
        add(label, paired(D, f"results/exp/acro/base/acro_est_{c}.json", f"results/exp/acro/{pol}/acro_est_{c}.json", optional=True),
            paired(D, f"results/exp/acro/v6/acro_est_{c}.json", f"results/exp/acro/{pol}/acro_est_{c}.json", optional=True))  # fmt: skip
    add("Split-S in Unreal", unreal_paired(D, "base", pol, ("split_s",)), unreal_paired(D, "v6", pol, ("split_s",)))
    return out


def retrained_table(levels: list) -> str:
    def share(k: int, n: int) -> str:
        return pct(k / n) if n >= 500 else f"{k} of {n}"

    rows = [[label, f"{bp['flights']:,}", share(bp["a"], bp["flights"]), share(vp["a"], vp["flights"]),
             f'<span class="{("up" if vp["gained"] > vp["lost"] else "down") if vp["p"] < 0.05 else ""}">{share(vp["b"], vp["flights"])}</span>',
             f"+{vp['gained']} / −{vp['lost']}", p_text(vp["p"])] for label, bp, vp in levels]  # fmt: skip
    return table(["Level", "Flights", "Published system", "Published policy, v6", "Retrained policy, v6", "Won / lost", "McNemar"],
                 rows, num=(1, 2, 3, 4, 5, 6), wide=True, compact=True, wrapfirst=True)  # fmt: skip


def retrained(D) -> str:
    """The general policy (and the split-S policy) trained again on v6 with the published recipe (server/train_v6.sh)
    and flown on the flights above."""
    x1 = paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/p6/eval_x1.json", optional=True)
    m = D.opt("results/train/est_rand_v6/metrics.jsonl")
    if not x1 or not m:
        return ""
    x1 = ordered(x1)
    last = m[-1]
    levels = retrained_levels(D)
    noise = {label: vp for label, _, vp in levels if label.startswith("Noise model")}
    mf = {r: mean_fail(D.get(f"results/exp/stage4/{r}/eval_x1.json")) for r in ("base", "v6", "p6")}
    kn = paired(D, "results/exp/stage4/v6/eval_x1.json", "results/exp/stage4/v6/eval_x1_known.json")
    pf = paired(D, "results/exp/stage4/v6/eval_perfect.json", "results/exp/stage4/p6/eval_perfect.json")
    cd, cdp, sh = x1["climb_dive"], pf["climb_dive"], x1["sprint_hairpin"]
    better = [n for n, r in x1.items() if r["p_mcnemar"] < 0.05 and r["gained"] > r["lost"] and n != "climb_dive"]
    worse = [n for n, r in x1.items() if r["p_mcnemar"] < 0.05 and r["gained"] < r["lost"]]
    worse_pf = [n for n, r in pf.items() if r["p_mcnemar"] < 0.05 and r["gained"] < r["lost"] and n not in worse]
    lap = 100 * (sum(r["b_lap"] for r in x1.values()) / sum(r["a_lap"] for r in x1.values()) - 1)
    every = all(r["b"] > r["a"] and r["p"] < 0.05 for r in noise.values())
    nx = noise["Noise model, detector noise"]

    def names(ns):
        ns = ["the " + NAMES[n].lower() for n in ns]
        return " and ".join(", ".join(ns).rsplit(", ", 1))

    sy = next((vp for label, _, vp in levels if label.startswith("Synthetic")), None)
    sy_txt = (f" With the real detector on rendered frames the two policies are level on the random tracks, {sy['b']} and "
              f"{sy['a']} of {sy['flights']:,}, {p_text(sy['p'])}." if sy and sy["p"] >= 0.05 else "")  # fmt: skip
    ue = [(label, vp) for label, _, vp in levels if label.startswith("Unreal, ")]
    ue_txt = ""
    if ue and all(vp["a"] == vp["b"] == vp["flights"] for _, vp in ue):
        ue_txt = (" In Unreal both policies complete every flight they flew on v6, "
                  + " and ".join(f"{vp['flights']} on the {label.split(', ', 1)[1]}" for label, vp in ue) + ".")  # fmt: skip
    elif ue:
        ue_txt = " In Unreal the retrained policy completes " + " and ".join(
            f"{vp['b']} of {vp['flights']} on the {label.split(', ', 1)[1]}, against {vp['a']}" for label, vp in ue) + "."  # fmt: skip
    worse_txt = ""
    if worse:
        w0 = x1[worse[0]]
        worse_txt = (f"It loses on {names(worse)}" + (f", {pct(w0['a_3laps'])} to {pct(w0['b_3laps'])}" if len(worse) == 1 else "")
                     + (f", and with exact corners on {names(worse_pf)}." if worse_pf else "."))  # fmt: skip
    elif worse_pf:
        worse_txt = f"With exact corners it loses on {names(worse_pf)}."
    split_txt = ""
    ac = {c: paired(D, f"results/exp/acro/v6/acro_est_{c}.json", f"results/exp/acro/p6/acro_est_{c}.json", optional=True)
          for c in ("perfect", "x1")}  # fmt: skip
    ma = D.opt("results/train/est_acro_v6/metrics.jsonl")
    if all(ac.values()) and ma:
        a, b = ac["perfect"]["split_s"], ac["x1"]["split_s"]
        lap_s = 100 * (b["b_lap"] / b["a_lap"] - 1)
        chance = all(r["p_mcnemar"] >= 0.05 for r in (a, b))
        su = next((vp for label, _, vp in levels if label == "Split-S in Unreal"), None)
        su_txt = ("" if not su else f" In Unreal it completes {su['b']} of {su['flights']} flights, as the published split-S policy "
                  f"does." if su["a"] == su["b"] else f" In Unreal it completes {su['b']} of {su['flights']} flights, against {su['a']}.")  # fmt: skip
        split_txt = (f"<p>The split-S policy was trained again the same way, from its own teacher, for "
                     f"{ma[-1]['env_steps'] / 1e6:.0f} million steps up to iteration {ma[-1]['iteration']:,}, where the published "
                     f"checkpoint was taken. With exact corners it completes {pct(a['b_3laps'])} of the split-S flights, against "
                     f"{pct(a['a_3laps'])} for the published split-S policy on v6, and with detector noise {pct(b['b_3laps'])} "
                     f"against {pct(b['a_3laps'])}"
                     + (", neither difference beyond chance. " if chance else f", {p_text(a['p_mcnemar'])} and {p_text(b['p_mcnemar'])}. ")
                     + f"Its laps take {abs(lap_s):.1f}% {'longer' if lap_s > 0 else 'less time'}.{su_txt}</p>")  # fmt: skip
    how_txt, dp = "I have not traced how it does it.", D.opt("results/exp/diag_policy/climb_dive_x1_pair.json")
    if dp:
        w = dp["lost_by_a"]  # the flights only the retrained policy completes
        pub, ret = w["published"], w["retrained"]
        how_txt = (f"Traces show how. On {dp['flights']} flights of the climb and dive alone, both policies on v6, the retrained "
                   f"policy completes {dp['three_laps']['retrained']} and the published one {dp['three_laps']['published']}. In "
                   + (f"the {w['n']} flights only the retrained policy completes, both start with the wrong next gate, so the "
                      "difference comes after the start." if pub["wrong_at_start"] == ret["wrong_at_start"] == w["n"] else
                      f"the {w['n']} flights only the retrained policy completes, {pub['wrong_at_start']} start with the wrong next "
                      f"gate for the published policy and {ret['wrong_at_start']} for the retrained one.")
                   + f" The published policy then loses sight of the course. It sees {pub['in_view'][0]:.1f} gates per frame in the "
                   f"first half second and {pub['in_view'][-1]:.1f} between 2.5 and 3 s, and v6 first changes its mind at a median of "
                   f"{pub['first_change_s']:.1f} s, too late in {pub['never_right']} of the {w['n']}. The retrained policy keeps "
                   f"about {round(min(x for x in ret['in_view'] if x is not None))} gates in view through those three seconds, and "
                   f"v6 puts the index right at a median of {ret['right_again_s'][1]:.1f} s.")  # fmt: skip
    return f"""
<p>The published policy learned to fly on the published estimator, so some of what it does may suit that estimator's
errors. I trained the general policy again on v6 with the published recipe. The arguments stored with the published
checkpoint were used as they are, plus <code>--est v6</code>. That means the same teacher to start from, the same seed,
the same PPO settings and {last["env_steps"] / 1e9:.1f} billion steps. It took {last["wall_s"] / 3600:.1f} hours on the RTX
4090. Then it flew the same flights as the others.</p>
{retrained_table(levels)}
<p>{"At every noise level" if every else "At the noise-model level"} the retrained policy completes more flights of the
seven track sets than the published policy on v6. With the detector noise model it wins {nx["gained"]} flights and loses
{nx["lost"]}, {p_text(nx["p"])}, and fails {mf["p6"]:.2f}% of the flights on average against {mf["v6"]:.2f}%.{sy_txt}{ue_txt}
The gain is not spread evenly.</p>
{fig(paired_fig(x1, "Three-lap rate on v6, published policy against the retrained policy", lo=90, names=("published policy", "retrained policy")),
     "<b>Published policy against the retrained policy, both on v6,</b> detector noise model, the same 2,048 flights per track set. 95% intervals, exact McNemar test.")}
{paired_table(x1, names=("Published policy", "retrained"))}
<p>The climb and dive goes from {pct(cd["a_3laps"])} to {pct(cd["b_3laps"])}, close to the
{pct(kn["climb_dive"]["b_3laps"])} that an announced start gate gives v6, and with exact corners the retrained policy
completes {n3(cdp, "b"):,} of {cdp["flights"]:,} flights there. A policy that learned on v6 copes with the start that no
estimator rule could resolve.{"" if dp else " " + how_txt}{f" It also gains on {names(better)}." if better else ""}
{worse_txt} Its laps take {abs(lap):.1f}% {"longer" if lap > 0 else "less time"} on average.</p>
{f"<p>{how_txt}</p>" if dp else ""}
{split_txt}
<p>One training run is one sample. The published policies are one run each as well, so part of each difference may
come from the run and not from the estimator.</p>
"""


def results(D) -> str:
    rt = retrained(D)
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
{f"<h3>A policy trained on v6</h3>{rt}" if rt else ""}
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
<p>All of it is in the commits on top of the tag <code>published</code>.</p>
"""


def incident(D) -> str:
    return f"""
<p class="lede">On the first evening one of the two graphics cards dropped off the PCI bus under my load, and the reboot
that should have cleared it hung. The server was unreachable for 14 hours, until someone power-cycled it the next
morning. The same card has dropped four more times since. Three of those came while none of my jobs ran, and one in a
load test the owner asked for. This section is the account of that.</p>
<ul class="timeline">
<li><time>Aug 20 to Nov 5</time>The kernel log holds 14 earlier entries of the same fault on the same card, <code>NVRM: Xid 79, GPU has fallen off the bus</code> at PCI address 42:00. They predate this work.</li>
<li><time>Nov 22, afternoon</time>I ran jobs on both cards at once.</li>
<li class="bad"><time>Nov 22, 16:27:56</time>Xid 79 on card 1. After it, CUDA failed to initialise on both cards.</li>
<li class="bad"><time>The next 28 minutes</time>My two queued jobs did not stop. JAX fell back to the CPU without an error, and the jobs held about 25 cores of a machine other people share until I noticed and killed them.</li>
<li><time>18:56</time>With the owner's approval I ran <code>sudo systemctl reboot</code>. The machine answered pings afterwards but no port opened again. It had hung on the way down or on the way up.</li>
<li><time>Nov 23, 09:00</time>Power cycle on site. Both cards are listed again and the kernel log shows no new fault.</li>
<li class="bad"><time>Nov 24, 01:41 and 23:52</time>Xid 79 on card 1 twice, with no job of mine on the machine. My last GPU job had ended at 17:06 on Nov 23. The server was restarted at 10:04 in between.</li>
<li class="bad"><time>Nov 30, 01:22</time>Xid 79 on card 1, three and a half days after a restart on Nov 26. CUDA fails on both cards until the next reboot.</li>
<li class="bad"><time>Nov 30, 15:21</time>At the owner's request I capped both cards at 300 W and loaded both at once. Card 1 fell off the bus after 67 seconds, drawing its capped 300 W at 64 °C. Card 0 ran on at 300 W.</li>
<li><time>Nov 30, 16:16 to 16:36</time>After the owner worked on the cards, both ran under full load without a fault, 7.5 minutes at 300 W each and then 11.5 minutes with card 0 drawing up to 561 W and card 1 up to its 450 W limit.</li>
<li><time>Dec 1, 18:44 to Dec 2, 13:21</time>My remaining runs, 18.6 hours on card 0, ended without a fault on either card. Card 1 carried another project's worker in that time, idle whenever I looked.</li>
</ul>
<h3>What I changed afterwards</h3>
<ul>
<li>Every job now goes through one wrapper, <code>bin/job</code>. It uses card 0 only and takes a lock, so jobs run one at a time.</li>
<li>Before a job starts, the wrapper checks that <code>nvidia-smi</code> reports no lost device and that CUDA initialises. If not, the job does not start.</li>
<li><code>JAX_PLATFORMS=cuda,cpu</code> makes JAX raise an error when it cannot open the GPU. A job can no longer drift to the CPU.</li>
<li>Queues stop at the first slice that fails.</li>
<li>Jobs run at a lower priority than other people's work.</li>
</ul>
{callout("<p>Card 1 has logged the same fault 19 times between Aug 20 and Nov 30. A restart does not cure it. The card failed again 14 hours after the restart of Nov 24 and three and a half days after the one of Nov 26. In 16 of the 19 the driver marked card 0 as needing a reboot too, so one faulty card takes both out of service. The drop of Nov 30 came with both cards held at 300 W and the processor idle, far below the 1,600 W the power supply is rated for. That points at card 1, its power cable or its slot rather than at the supply. Since the owner's work on the cards there has been no fault, but card 1 has carried little load in that time, so I would still watch the kernel log for <code>Xid 79</code> when it next runs a long job. Apart from the owner's load tests I did not use card 1 again. On the morning of Nov 23 another user's job was running on it.</p>", "warn", "For whoever maintains the machine")}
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
python scripts/diag_belief_plot.py $B.npz --out $B
<span class="c"># the six layouts as eval_est.py flies them, two estimators, then the flights each loses against the other</span>
L=runs/diag/belief/layouts_x1
python scripts/diag_belief.py --block layouts --cond x1 --out ${L}_base.npz
python scripts/diag_belief.py --block layouts --cond x1 --est v6 --out ${L}_v6.npz
python scripts/diag_pair.py ${L}_base.npz ${L}_v6.npz --names base v6 --out ${L}_pair.json</code></pre>
<h3>Train a policy on v6</h3>
<pre><code><span class="c"># the published arguments of the general policy, plus the estimator preset</span>
python scripts/train_est.py --variant rand --name est_rand_v6 --seed 407 --set ppo.total_steps=2.5e9 \\
    est.place_mem_w=0.3 est.rescue_after_next=False --est v6</code></pre>
<h3>Where things are</h3>
"""  # the file table is appended by content.sections

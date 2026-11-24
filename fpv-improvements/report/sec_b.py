"""Report sections: the causes, the v6 estimator and its bench."""

from __future__ import annotations

import json
import math

import svg
from common import LAYOUTS, NAMES, callout, fig, pct, pending, table, test_count

FIX_ORDER = ["range", "tilt", "fit", "seen", "anchors", "entry", "evidence", "direction", "rigid", "stall"]
FIX_LABEL = {
    "range": "range from\nangles", "tilt": "tilt in the\nfirst frames", "fit": "fit\ntie-break",
    "seen": "seen-next\nprior", "anchors": "far\nanchors", "entry": "entry-side\nprior", "evidence": "evidence\nrelock",
    "direction": "pass\ndirection", "rigid": "rigid\nscoring", "stall": "standstill\nmoves on",
}  # fmt: skip


def causes(D) -> str:
    rs = D.get("report/data/range_study.json")
    bs = D.get("report/data/bench_series.json")
    tracks = D.get("report/data/tracks.json")
    range_fig, range_txt = pending("report/data/range_study.json"), ""
    if rs:
        c = rs["curves"]["0.0"]
        ser = []
        for key, name, cls in (("edge_px", "longest pixel edge, published", "old"), ("ang_pair", "angle between corner rays, v6", "new")):
            ser.append(dict(name=name, cls=cls, x=[p["angle"] for p in c[key]], y=[100 * p["p50"] for p in c[key]],
                            band=([100 * p["p5"] for p in c[key]], [100 * p["p95"] for p in c[key]]), dots=True))  # fmt: skip
        range_fig = svg.lines(ser, "angle between the gate and the optical axis [degrees]", "range error", ylo=-45, yhi=10,
                              xlo=0, xhi=60, yunit="%", zero_line=True, label="Range error of two size-based estimates by off-axis angle")  # fmt: skip
        s = c["summary"]
        worst_bin = min(c["edge_px"], key=lambda p: p["p50"])
        range_txt = (f"With exact corners, gates {worst_bin['angle'] - 2.5:.0f} to {worst_bin['angle'] + 2.5:.0f} degrees off axis read "
                     f"{-100 * worst_bin['p50']:.0f}% too near in the median, and the worst of {rs['gates']:,} simulated views reads "
                     f"{-100 * s['edge_px']['worst']:.0f}% too near. Beyond 4 m the error has a mean of {100 * s['edge_px']['mean']:+.1f}% and "
                     f"an rms of {100 * s['edge_px']['rms']:.1f}%. Measuring the angle between the rays through two corners instead gives "
                     f"{100 * s['ang_pair']['mean']:+.1f}% and {100 * s['ang_pair']['rms']:.1f}%.")  # fmt: skip
    tilt_fig, wait_txt = pending("report/data/bench_series.json"), ""
    if bs:
        t = [i * bs["dt"] for i in range(len(bs["configs"]["v5"]["series"]["tilt_mean"]))]
        keep = [i for i, v in enumerate(t) if v <= 3.0]
        ser = [dict(name=f"{nm}, mean", cls=cls, x=[t[i] for i in keep], y=[bs["configs"][k]["series"]["tilt_mean"][i] for i in keep],
                    band=([0.0 for _ in keep], [bs["configs"][k]["series"]["tilt_p90"][i] for i in keep]))
               for k, nm, cls in (("v5", "published", "old"), ("v6", "v6", "new"))]  # fmt: skip
        tilt_fig = svg.lines(ser, "time since the start of the flight [s]", "tilt error", ylo=0, yhi=12, xlo=0, xhi=3, yunit="°",
                             label="Tilt error of the estimator over the first three seconds")  # fmt: skip
        w5 = bs["configs"]["v5"]["waiting"]
        g4 = w5["table"]["slalom"]["G4"]
        wait_txt = (f"In the kinematic bench described below, {bs['waiting']} starts are held still for four seconds. The published "
                    f"estimator leaves {pct(w5['total']['untracked_stuck'])} of them with a next gate that is only a prediction from the "
                    f"list for the whole time, and {pct(w5['total']['after_next_stuck'])} with the gate after next more than a metre from "
                    f"where it is. In front of G4 of the slalom that is {g4['after_next_stuck']} of {w5['per_gate']} starts, the picture in "
                    f"the slalom sheet above.")  # fmt: skip
    sym_fig = pending("report/data/tracks.json")
    if tracks:
        f8 = tracks["figure8"]
        cx = sum(p[0] for p in f8["pos"]) / 6
        cy = sum(p[1] for p in f8["pos"]) / 6
        ghost = dict(pos=[[2 * cx - p[0], 2 * cy - p[1], p[2]] for p in f8["pos"]], yaw=[a + math.pi for a in f8["yaw"]])
        cd = tracks["climb_dive"]
        cx2, cy2 = sum(p[0] for p in cd["pos"]) / 6, sum(p[1] for p in cd["pos"]) / 6
        ghost2 = dict(pos=[[2 * cx2 - p[0], 2 * cy2 - p[1], p[2]] for p in cd["pos"]], yaw=[a + math.pi for a in cd["yaw"]])
        sym_fig = ('<div class="grid2">' + svg.track_map(f8, w=380, h=290, title="Figure-8 and its copy turned by half a turn", ghost=ghost, show_path=False, pad=1.6)
                   + svg.track_map(cd, w=380, h=290, title="Climb and dive and its copy, with gate heights", ghost=ghost2, show_path=False, heights=True, pad=2.3, label_side=-1.0) + "</div>")  # fmt: skip
    return f"""
<p class="lede">Reading the estimator against those traces turned up six causes. Each one is small. Together they explain
why a belief starts wrong and why it then stays wrong.</p>

<h3>1. Range was read from the length of a pixel edge</h3>
<p>When a gate is too far away for its four corners to fix its pose, <code>geometry.gate_pose</code> takes the range from
the gate's size in the image. It used the longest edge in pixels. A pinhole camera stretches things toward the border of
the image, so a gate off to the side has longer pixel edges than the same gate straight ahead at the same distance, and it
reads as nearer. {range_txt}</p>
{fig(range_fig, "<b>Range error of a gate beyond 4 m against its angle from the optical axis,</b> exact corners. Line and dots are the median, the band holds 90% of the views. The camera's field of view reaches about 60 degrees at the image corners.")}
<p>A far gate that reads 20% too near sits more than a metre from where the list says it should be. A matching that ought
to explain two gates then explains one, and ties with wrong matchings.</p>

<h3>2. The estimator starts level and the drone does not</h3>
<p>Episodes spawn the drone tilted by up to 8.6 degrees per axis. The estimator starts with zero tilt and corrects it with
a gain of 0.05 per frame, using one component of the gate edges. Until that has converged, a gate 5 m ahead is drawn up to
0.75 m too high or too low. The opening of a gate is 0.4 m.</p>
{fig(tilt_fig, "<b>Tilt error over the first three seconds of 480 bench flights that start 10 degrees nose-down.</b> Line is the mean, the band reaches up to the 90th percentile.")}

<h3>3. Many matchings tie at the first lock, and the first one won</h3>
<p>At the first frame the estimator tries every way of matching the gates it sees to the course list and keeps the one
that explains the most detections. With two gates in view several matchings explain both, and the code kept the first in
its list. Two of the tracks make this worse. Turned by 180 degrees the figure-8 lands on itself, and a gate looks the same
from both sides. The climb and dive does the same except for its heights.</p>
{fig(sym_fig, "<b>Two tracks that map onto themselves.</b> Magenta is the track, grey the same track turned by half a turn about its centre. Where a grey gate covers a magenta one, a camera cannot tell the two placements apart from those gates alone.", wide=True)}

<h3>4. Only near gates could anchor a matching</h3>
<p>A matching starts from one gate whose pose the corners fix well, and only gates nearer than 3.55 m qualified. On the
first second of a long leg no gate does. The estimator had no means to correct itself there, which is where a drone that
has just passed the wrong gate needs it.</p>

<h3>5. A belief was marked against its own answers</h3>
<p>To decide whether to give up its belief, the estimator compares how many detections the belief explains with how many
the best alternative explains. It scored the belief on its own tracked gate positions. Those follow the detections
whatever label they carry. A wrong labelling that tracks every visible gate scores full marks and is never questioned.</p>

<h3>6. A pilot that waits, and an estimator that waits for the pilot</h3>
<p>The policy slows down and holds position when the gates it is shown do not make a course it can fly. While the drone
holds still the camera sees the same frame again, and none of the published rules changes the belief. Nothing ends the
standoff until the 30 seconds are over. {wait_txt}</p>
"""


def fixes(D) -> str:
    cum = D.get("tests/explore_cumulative.json")
    abl = D.get("tests/explore_ablation.json")
    bs = D.get("report/data/bench_series.json")
    cum_fig = abl_fig = wait_tab = pending("kinematic bench results")
    rp = D.get("report/data/replay_bench_figure8.json")
    replay_fig = pending("report/data/replay_bench_figure8.json")
    if rp:
        wrong = [100 * sum(p["wrong"]) / len(p["wrong"]) for p in rp["panels"]]
        replay_fig = fig(svg.replay(rp, "replay-bench"),
                         f"<b>One bench flight on the figure-8, started in front of G2, on both estimators.</b> Press Play or drag the slider. "
                         f"The black dot is the drone and the green gate is the true next gate. The square is where the estimator shows the next gate, "
                         f"and the small circle the gate after it. The trail turns red while the square is in the wrong place, which is "
                         f"{wrong[0]:.0f}% of this flight on the published estimator and {wrong[1]:.0f}% on v6. In the bench the drone keeps "
                         f"to the right path whatever it is shown. A real pilot would have followed the square.", wide=True)  # fmt: skip
    head = ""
    if cum:
        names = ["v5 (published)"] + [f"+ {f}" for f in FIX_ORDER]
        have = [n for n in names if f"{n} | noisy" in cum]
        items = []
        for n in have:
            r = cum[f"{n} | noisy"]
            lab = "published" if n.startswith("v5") else "+ " + FIX_LABEL[n[2:]]
            items.append(dict(label=lab, value=100 * r["spell_frac"], cls="old" if n.startswith("v5") else "new",
                              sub=f"next gate shown in the wrong place on {pct(r['pose_wrong'], 2)} of all steps"))  # fmt: skip
        cum_fig = svg.columns(items, w=1000, h=340, label="Flights with a wrong next gate for 0.3 s, fixes added one at a time",
                              ylab="flights with a 0.3 s wrong spell")  # fmt: skip
        a, b = cum[f"{have[0]} | noisy"], cum[f"{have[-1]} | noisy"]
        head = (f"With every fix on, the share of bench flights in which the next gate is shown in the wrong place for at least 0.3 s "
                f"falls from {pct(a['spell_frac'])} to {pct(b['spell_frac'])}, and the share of steps from {pct(a['pose_wrong'], 2)} to {pct(b['pose_wrong'], 2)}.")  # fmt: skip
    if abl:
        full = abl["v6 (all fixes) | noisy"]
        rows = [dict(label="v6, every fix on", value=100 * full["spell_frac"], cls="new", strong=True)]
        for f in FIX_ORDER:
            k = f"v6 without {f} | noisy"
            if k in abl:
                rows.append(dict(label="without " + FIX_LABEL[f].replace("\n", " "), value=100 * abl[k]["spell_frac"], cls="old",
                                 note=f"wrong list gate on {pct(abl[k]['idx_wrong'])} of steps"))  # fmt: skip
        abl_fig = svg.hbars(rows, label="Flights with a wrong next gate for 0.3 s, one fix removed at a time", label_w=250)
    if bs:
        rows = []
        w5, w6 = bs["configs"]["v5"]["waiting"], bs["configs"]["v6"]["waiting"]
        for key, lab in (("untracked", "At the first look, next gate is only a list prediction"),
                         ("pose_wrong", "At the first look, next gate shown in the wrong place"),
                         ("after_next_off", "At the first look, gate after next more than 1 m off"),
                         ("untracked_stuck", "For the whole 4 s, next gate is only a list prediction"),
                         ("after_next_stuck", "For the whole 4 s, gate after next more than 1 m off")):  # fmt: skip
            rows.append([lab, pct(w5["total"][key]), pct(w6["total"][key])])
        rows.append(["Different next-gate labels offered in 4 s, mean", f"{w5['labels_offered']:.2f}", f"{w6['labels_offered']:.2f}"])
        wait_tab = table([f"{bs['waiting']} starts held still in front of a gate", "Published", "v6"], rows, num=(1, 2), wrapfirst=True)
    noise_tab = ""
    if bs and bs.get("noise"):
        rows = [[f"{r['px']:g} px, {100 * r['miss']:.0f}% missed", pct(r["v5"]["spell_frac"]), pct(r["v6"]["spell_frac"]),
                 pct(r["v5"]["pose_wrong"], 2), pct(r["v6"]["pose_wrong"], 2)] for r in bs["noise"]]  # fmt: skip
        pub = D.get("results/published/unreal_slalom_24_flights.json")
        scale = ""
        if pub:
            e = pub["det_stats"]["next_err_px"]
            scale = (f" For scale, the detector's corner error on the published Unreal slalom run has a median of {e['p50']:.2f} pixels, "
                     f"a 90th percentile of {e['p90']:.2f} and a 99th of {e['p99']:.1f}.")  # fmt: skip
        noise_tab = ("<h3>With worse detections</h3><p>The same 480 flights with more corner noise and more missed detections."
                     + scale + "</p>"
                     + table(["Corner noise and misses", "Flights with a wrong spell, published", "v6", "Steps with the next gate in the wrong place, published", "v6"],
                             rows, num=(1, 2, 3, 4)))  # fmt: skip
    v6_x1 = D.get("results/exp/stage4/v6/eval_x1.json")

    def mean3(d):  # mean three-lap rate over the seven blocks of an eval_est.py result
        return sum(b["frac_3_laps"] for b in [d["random"], *d["scenarios"].values()]) / (1 + len(d["scenarios"]))

    def card(key, tag, h, p, cause):
        ev = [cause]
        if abl and f"v6 without {key} | noisy" in abl:
            ev.append(f"Bench without it: {pct(abl[f'v6 without {key} | noisy']['spell_frac'])} of flights with a wrong spell, "
                      f"against {pct(abl['v6 (all fixes) | noisy']['spell_frac'])} with everything on.")  # fmt: skip
        off = D.path(f"results/exp/stage4/m_{key}/eval_x1.json")
        if v6_x1 and off.exists():
            ev.append(f"Closed loop without it: {pct(mean3(json.loads(off.read_text())))} three laps on average over the seven "
                      f"track sets, against {pct(mean3(v6_x1))}.")  # fmt: skip
        return f'<div class="fix"><span class="tag">{tag}</span><h4>{h}</h4><p>{p}</p><div class="ev">{" ".join(ev)}</div></div>'

    return f"""
<p class="lede">Every fix is an option of the estimator's configuration and every option is off by default. The preset
<code>--est v6</code> turns them all on. No network is retrained, so the published policy and detector checkpoints are
used as they are.</p>
<p>Without the preset the code behaves as before, bit for bit. I checked that on 72 noisy flights of 302 steps against
the code at the published commit. Every state value and every decision is identical.</p>
<div class="fixes wide">
{card("range", 'size_range="angular"', "Range from angles", "Far gates get their range from the angle between the rays through two corners, which does not depend on where in the image the gate is.", "Cause 1.")}
{card("tilt", "tilt_fast, tilt_full_frames=20", "Tilt in the first frames", "For the first 20 tilt measurements a gate nearer than 1.5 m gives the whole up vector instead of one component, and these measurements are averaged in directly before the slow filter takes over. The Kalman filter's own tilt states are told, or they take part of the correction back one frame later.", "Cause 2.")}
{card("fit", "fit_weight=0.3", "Closeness of fit breaks ties", "Among matchings that explain the same detections, the estimator takes the one whose gates land nearest to them.", "Cause 3.")}
{card("seen", "next_seen_weight=0.3", "The next gate should be one the camera sees", "A matching whose next gate is one of the detected gates is preferred over one whose next gate is only a prediction from the list.", "Cause 3.")}
{card("anchors", "anchor_range=8", "Far gates can anchor", "Gates up to 8 m away can start a matching. Their heading is uncertain at that range, so the code also tries the mirrored heading.", "Cause 4.")}
{card("entry", "entry_weight=0.4", "A gate close ahead is seen from its entry side", "A matching that turns a gate within 3 m of the camera round, so that the drone would already be past it, loses 0.4. This is what tells the figure-8 from its half-turn twin. I added it after the first closed-loop run, when far anchors and the fit tie-break had started to pick the twin.", "Cause 3, the half-turn symmetry.")}
{card("evidence", "reloc_evidence=10", "Strong evidence relocks sooner", "A rival that explains several more gates than the belief no longer has to wait the full ten frames.", "Cause 5.")}
{card("direction", "pass_dir", "Remember which way the drone went through", "A gate looks the same from both sides until the drone has flown through it. After that its direction is known, and a matching that needs it reversed is penalised.", "Cause 3, the half-turn symmetry.")}
{card("rigid", "scur_rigid", "The belief is scored like its rivals", "Before scoring, the list is refitted rigidly to the gates the estimator tracks. A wrong labelling then has to put every list gate in a believable place, as a rival has to.", "Cause 5.")}
{card("stall", "stall_steps=30", "A standstill moves the belief on", "When the estimated speed has stayed under 0.7 m/s for 0.6 s with a gate in view, the estimator moves to the best matching that names a next gate it has not tried in this standstill. The policy is shown another course and flies it or keeps waiting for the one after.", "Cause 6.")}
<div class="fix"><span class="tag">removed</span><h4>Three things I tried and took out</h4><p>A prior on course order, which preferred matchings that name the gates in view as the next gate and the one after it, cost crashes on the split-S and earned too little on the flat tracks. A check on gate heights, meant for the climb and dive, changed nothing there and lost flights on the hairpin track. The first version of the standstill rule acted only when the next gate was untracked, which missed the slalom hovers.</p><div class="ev">The numbers are under the closed-loop results.</div></div>
</div>

<h3>A bench that needs no simulator</h3>
<p>I developed eight of the ten fixes on a kinematic bench, <code>tests/kinematic.py</code>. A point drone follows a
smooth path through the gates at cruise speed whatever the estimator believes. The project's camera model projects the
gates, and the estimator runs on those detections and on an IMU signal that matches the path. The bench tests the
estimator's logic on its own and runs on a laptop CPU. It was all I had for one night, because the server was down. It
does not replace a closed-loop test, since a real drone reacts to what it is shown. The other two fixes, the entry-side
prior and the standstill rule, came out of the closed-loop runs and do not move the bench numbers.</p>
{replay_fig}
<p>{head} The 480 flights cover the six named tracks from every start gate and 192 generated tracks, with shifted gates,
a 10 degree tilt at the start, 0.15 pixels of corner noise and 2% missed detections.</p>
{fig(cum_fig, "<b>Fixes added one at a time, in the order of the columns.</b> Share of 480 bench flights in which the estimator shows the next gate in the wrong place for at least 0.3 s without a break.", wide=True)}
{fig(abl_fig, "<b>One fix removed at a time from the full set.</b> Same measure. The tilt and range fixes carry the most. The note on each bar in the tooltip gives the share of steps with the wrong list gate.")}
{noise_tab}
<h3>What a waiting pilot is shown</h3>
<p>The second bench holds the drone still in front of each start gate for four seconds.</p>
{wait_tab}
<p>The first look is the state after half a second. After 0.6 seconds at a standstill v6 starts to offer other labellings,
which is why it shows more than one label per start. In closed loop the standstill ends as soon as the policy is shown
a course it can fly.</p>
{callout(f"<p>The repository now has a test folder. <code>python -m pytest tests -q</code> runs {test_count()} tests of the camera geometry, the estimator and the paired comparison in under a minute on a CPU, with no simulator installed.</p>", "", "Tests")}
"""

"""Report sections: hero, the project, the reproduction, the diagnosis."""

from __future__ import annotations

import svg
from common import BLOCKS, LAYOUTS, NAMES, PUBLISHED, callout, chip, ci, fig, pct, pending, table


def view_svg(view: dict) -> str:
    """The pilot's camera view as the project's pinhole model projects it (320 x 180, drawn cropped to the middle
    three quarters): floor grid, horizon, gates far to near, and the two gates the estimator has to name."""
    (hx0, hy0), (hx1, hy1) = view["horizon"]
    slope = (hy1 - hy0) / (hx1 - hx0)
    ya, yb = hy0 + slope * (-40 - hx0), hy0 + slope * (360 - hx0)
    g = ['<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#131826"/>'
         '<stop offset="1" stop-color="#2a3350"/></linearGradient><linearGradient id="floor" x1="0" y1="0" x2="0" y2="1">'
         '<stop offset="0" stop-color="#3a3e49"/><stop offset="1" stop-color="#1c1e24"/></linearGradient>'
         '<clipPath id="below"><polygon points="-40,{:.1f} 360,{:.1f} 360,260 -40,260"/></clipPath></defs>'.format(ya, yb),
         '<rect x="-40" y="-40" width="400" height="260" fill="url(#sky)"/>',
         f'<polygon points="-40,{ya:.1f} 360,{yb:.1f} 360,260 -40,260" fill="url(#floor)"/>']  # fmt: skip
    lines = "".join(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in run)}"/>' for run in view["grid"])
    g.append(f'<g clip-path="url(#below)" fill="none" stroke="#8d94a8" stroke-width="0.35" opacity="0.3">{lines}</g>')
    nxt = view["start"]
    for gate in view["gates"]:
        o = " L".join(f"{x:.1f},{y:.1f}" for x, y in gate["outer"])
        i = " L".join(f"{x:.1f},{y:.1f}" for x, y in gate["inner"])
        g.append(f'<path d="M{o} Z M{i} Z" fill-rule="evenodd" class="g-outer"/>')
    centre = {(gate["i"] - nxt) % 6: sum(p[0] for p in gate["outer"]) / 4 for gate in view["gates"]}
    for gate in view["gates"]:
        k = (gate["i"] - nxt) % 6
        if k > 1:
            continue
        xs, ys = [p[0] for p in gate["outer"]], [p[1] for p in gate["outer"]]
        x0, x1, y0, y1 = min(xs) - 2.5, max(xs) + 2.5, min(ys) - 2.5, max(ys) + 2.5
        c = 5 if k == 0 else 3
        for bx, by, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
            g.append(f'<path d="M{bx + sx * c:.1f},{by:.1f} L{bx:.1f},{by:.1f} L{bx:.1f},{by + sy * c:.1f}" fill="none" '
                     f'stroke="#fff" stroke-width="{0.8 if k == 0 else 0.55}" opacity="{0.95 if k == 0 else 0.75}"/>')  # fmt: skip
        lab = f"{'next' if k == 0 else 'after next'}  G{gate['i'] + 1}  {gate['depth']:.1f} m"
        if k == 0:  # above the gate
            tx, ty, anchor = (x0 + x1) / 2, y0 - 3.2, "middle"
        else:  # beside the gate, on the side away from the next gate, so the two labels cannot collide
            left = centre[1] < centre.get(0, 1e9)
            tx, ty, anchor = (x0 - 3.5 if left else x1 + 3.5), (y0 + y1) / 2 + 1.5, ("end" if left else "start")
        g.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-family="ui-monospace, Menlo, monospace" '
                 f'font-size="{5.0 if k == 0 else 4.2}" fill="#fff" opacity="{0.95 if k == 0 else 0.8}">{lab}</text>')  # fmt: skip
    return f'<svg viewBox="40 22.5 240 135" role="img" aria-label="Camera view of a track from in front of a gate">{"".join(g)}</svg>'


def hero(D, title_html: str, lead: str, meta: list[str], stats: list[dict]) -> str:
    v = D.get("report/data/hero_view.json")
    view = view_svg(v) if v else ""
    cards = "".join(
        f'<div class="stat"><p class="k">{s["k"]}</p><p class="v">'
        + (f'<span class="from">{s["from"]}</span>' if s.get("from") else "")
        + f'{s["v"]}<span class="unit">{s.get("unit", "")}</span></p><p class="d">{s["d"]}</p></div>'
        for s in stats
    )
    return f"""<header class="hero"><div class="hero-inner">
<div><p class="eyebrow">Reproduction and improvement report</p><h1>{title_html}</h1>
<p class="lead">{lead}</p><ul class="meta">{"".join(f"<li>{m}</li>" for m in meta)}</ul></div>
<div><div class="view"><span class="hud">50 Hz  320 × 180</span>{view}</div>
<p class="viewcap">The pilot's view in front of G3 of the circuit, drawn with the project's camera model. Every gate is the
same magenta. The labels are what the state estimator has to work out.</p></div>
</div></header>
<div class="stats">{cards}</div>"""


def project(D) -> str:
    tracks = D.get("report/data/tracks.json")
    pub = PUBLISHED
    maps = ""
    if tracks:
        maps = '<div class="maps">' + "".join(
            svg.track_map(tracks[n], title=NAMES[n], sub=f"teacher lap {pub['teacher_tracks'][n][1]:.2f} s") for n in LAYOUTS
        ) + "</div>"  # fmt: skip
    p = pub["pipeline"]
    return f"""
<p class="lede">The goal is a network that flies a quadrotor through a course of gates from the image of its forward camera
alone. It outputs the four stick commands a human FPV pilot sends, which are thrust and the roll, pitch and yaw rates.
Everything runs in simulation.</p>
<p>The repository holds three systems, built one after the other. Each one removes a crutch the one before it needed.</p>

<h3>A teacher that flies from exact state</h3>
<p>PPO trains a small network, three layers of 256 units, on 8,192 simulated Crazyflie-class drones at once. Its input
is 43 numbers that the simulator knows exactly: velocity, attitude, body rates, the corners of the next two gates and its
own previous action. Crazyflow steps the physics at 500 Hz and the policy acts at 50 Hz. On the original circuit the
teacher completes three laps in every randomised episode, at {pub["circuit_teacher"]["lap"]} s per lap. A second teacher,
trained on generated tracks, does the same on six named tracks, five of which it never trained on.</p>

<h3>A student that flies from pixels</h3>
<p>A CNN with 2.43 million parameters sees the last three 320 × 180 frames and its previous action, and learns to copy
the teacher. Training is DAgger. The student flies, drifts into states the teacher would never reach, the teacher labels
those states, and the student trains on them. It learned on a fast ray-cast renderer first and finished on Unreal Engine
frames. On the circuit it knows it completes three laps in {pub["student"]["three_laps"]}% of {pub["student"]["n"]}
held-out episodes. On other tracks a five-frame version needs the next gate painted green, because one image of a track
it has not memorised does not say which gate comes next.</p>

<h3>A pipeline that needs nothing painted</h3>
<p>The newest system splits the job into parts. A CNN detector finds the corners of every visible gate. Written geometry
turns corners into distance and direction. A written state estimator matches what it sees to the course list it was given
before the flight, decides which gate is next, and estimates speed and tilt with the help of a simulated IMU. A PPO
policy, which is the teacher's network retrained on noisy estimates, flies on that. This report is mostly about the two
written parts in the middle.</p>

{fig('''<div class="pipe">
<div class="box"><div class="k">Input</div><div class="t">Camera frame</div><div class="s">320 × 180 pixels, 50 times a second. Every gate is magenta.</div></div>
<div class="box"><div class="k">CNN, 3.9 M parameters</div><div class="t">Gate detector</div><div class="s">Four corners and a confidence for each gate in view.</div></div>
<div class="box changed"><div class="k">Written code</div><div class="t">Geometry</div><div class="s">Corners to range, bearing and gate heading.</div></div>
<div class="box changed"><div class="k">Written code + IMU</div><div class="t">State estimator</div><div class="s">Which list gate is which, which one is next, speed and tilt.</div></div>
<div class="box"><div class="k">PPO, 3 × 256</div><div class="t">Flight policy</div><div class="s">Thrust and three body rates.</div></div>
</div>''', "<b>The perception pipeline.</b> The two highlighted parts are the ones this work changes. The detector and the policy are the published checkpoints throughout.", wide=True)}

<h3>The tracks</h3>
<p>Every track has six gates and is flown as a closed loop. A flight lasts 30 seconds and counts as a success when the
drone completes three laps, which is 18 gates. Per flight every gate moves by up to 0.3 m on each axis and turns by up to
0.2 rad, and the drone's mass, thrust, drag and command delay change. The pipeline knows the nominal course, not the
shifts.</p>
{fig(maps or pending("track maps"), "<b>The six named tracks, top view,</b> drawn from <code>fpv.track.SCENARIOS</code>. A bar is a gate, its arrow the direction of travel, the dashed line a smooth path through the gate centres. Lap times are the state-based teacher's, from the README.", wide=True)}

<h3>What the repository reports for the pipeline</h3>
{table(["Test", "Flights", "Three laps", "Crashes", "Lap time"], [
    ["Unreal, slalom", "24", f"{p['unreal_slalom'][0]} of {p['unreal_slalom'][1]}", str(p["unreal_slalom"][2]), f"{p['unreal_slalom'][3]} s"],
    ["Unreal, split-S", "24", f"{p['unreal_split_s'][0]} of {p['unreal_split_s'][1]}", str(p["unreal_split_s"][2]), f"{p['unreal_split_s'][3]} s"],
    ["Synthetic renderer, unseen random tracks", "2,048", f"{p['synth_random']['three_laps']}%", f"{p['synth_random']['crashes']}%", f"{p['synth_random']['lap']} s"],
    ["Synthetic renderer, six named tracks", "2,048 each", f"{p['synth_named']['mean']}% mean, {p['synth_named']['lo']}% to {p['synth_named']['hi']}%", f"{p['synth_named']['crashes']}% mean", ""],
], num=(1, 2, 3, 4), wrapfirst=True)}
<p>These are good numbers, and they leave room. On the named tracks one flight in thirteen does not finish, and the
slalom in Unreal lost four of 24. The README does not say why.</p>

<h3>Three levels of test</h3>
<p>The pipeline can be tested at three levels, and the results below name the level each time.</p>
<ul>
<li><b>Noise model.</b> No image is rendered. The estimator receives the true gate corners, either exact or disturbed by
a model of the detector's errors. On one RTX 4090 this runs 14,336 flights in about 90 seconds, so it is where I
measured most things.</li>
<li><b>Synthetic renderer.</b> A ray caster draws each frame and the real detector reads it.</li>
<li><b>Unreal.</b> Unreal Engine 5 draws each frame through Project AirSim and the real detector reads it. This is the
slowest level and the closest to a camera.</li>
</ul>
"""


def repro(D) -> str:
    pub = PUBLISHED
    rc, rt = D.get("results/repro/teacher_circuit.json"), D.get("results/repro/teacher_random.json")
    s5 = D.get("results/exp/stage5/base/pooled.json")

    def noise_cell(b, published):
        """Crashes per flight-minute with stick noise 0.2: text and whether the published rate is consistent with
        the count measured here (two Poisson counts over the same flight time, two standard errors)."""
        k, minutes = round(b["crash_rate"] * b["episodes"]), b["flight_minutes"]
        k_pub = published * minutes
        return f"{b['crashes_per_flight_minute']:.3f}", abs(k - k_pub) <= 2 * (k + k_pub) ** 0.5 + 0.0005 * minutes

    def teacher_row(name, b, n02, p3, lap, pn, lap_tol):
        txt, ok_n = noise_cell(n02, pn)
        same = abs(100 * b["frac_3_laps"] - p3) < 0.05 and abs(b["lap_time_s"]["flying_mean"] - lap) < lap_tol
        return [name, f"{b['episodes']:,}", f"{p3:.0f}%, {pct(b['frac_3_laps'], 0)}", f"{lap:.2f} s, {b['lap_time_s']['flying_mean']:.2f} s",
                f"{pn:g}, {txt} <span class='sub'>{round(n02['crash_rate'] * n02['episodes'])} crashes here</span>",
                chip("matches", "ok") if same and ok_n else chip("differs", "warn")]  # fmt: skip

    trows = []
    if rc:
        pc = pub["circuit_teacher"]
        trows.append(teacher_row("Circuit teacher, circuit", rc["randomised"], rc["noise"]["0.2"], pc["three_laps"], pc["lap"], pc["noise_crashes"], 0.015))
    if rt:
        for n in BLOCKS:
            blk = rt if n == "random" else rt["scenarios"][n]
            trows.append(teacher_row(f"Track teacher, {NAMES[n].lower()}", blk["randomised"], blk["noise"]["0.2"], *pub["teacher_tracks"][n], 0.006))
    teachers = (table(["Teacher and track", "Flights here", "Three laps, published and here", "Lap time, published and here",
                       "Crashes per flight-minute under stick noise, published and here", ""], trows, num=(1, 2, 3, 4), wide=True)
                if trows else pending("results/repro/teacher_circuit.json, teacher_random.json"))  # fmt: skip
    rows = [["Camera student and five-frame student, every row of the README tables", "README", "recomputed from the per-episode files on the model page",
             chip("matches", "ok")]]  # fmt: skip
    if s5:
        b = s5["random"]
        v, lo, hi = ci(round(b["frac_3_laps"] * b["flights"]), b["flights"])
        inside = lo <= pub["pipeline"]["synth_random"]["three_laps"] <= hi
        rows.append(["Pipeline on the synthetic renderer, random tracks, three laps", f"{pub['pipeline']['synth_random']['three_laps']}% of 2,048",
                     f"{v:.1f}% of {b['flights']:,} <span class='sub'>95% interval {lo:.1f} to {hi:.1f}</span>",
                     chip("consistent", "ok") if inside else chip("differs", "warn")])  # fmt: skip
        named = [s5[n] for n in LAYOUTS if n in s5]
        if len(named) == len(LAYOUTS):
            pm = pub["pipeline"]["synth_named"]
            k, n = sum(round(b["frac_3_laps"] * b["flights"]) for b in named), sum(b["flights"] for b in named)
            v, lo, hi = ci(k, n)
            rows.append(["Pipeline on the synthetic renderer, six named tracks, three laps",
                         f"{pm['mean']}% mean, {pm['n']:,} per track",
                         f"{v:.1f}% mean, {named[0]['flights']:,} per track <span class='sub'>95% interval {lo:.1f} to {hi:.1f}</span>",
                         chip("consistent", "ok") if lo <= pm["mean"] <= hi else chip("differs", "warn")])  # fmt: skip
    else:
        rows.append(["Pipeline on the synthetic renderer, random tracks, three laps", f"{pub['pipeline']['synth_random']['three_laps']}% of 2,048",
                     pending("results/exp/stage5/base/pooled.json"), ""])  # fmt: skip
    ue_pub, ue_here = D.path("results/published/unreal_slalom_24_flights.json"), D.path("results/exp/unreal/base/slalom.json")
    p3, pn = pub["pipeline"]["unreal_slalom"][:2]
    if ue_pub.exists() and ue_here.exists():
        import compare_runs

        r = compare_runs.compare(compare_runs.blocks(ue_pub), compare_runs.blocks(ue_here))["slalom"]
        here, same = round(r["b_3laps"] * r["flights"]), r["gained"] == 0 and r["lost"] == 0
        note = "the same flights fail as in the published per-flight file" if same else f"{r['gained'] + r['lost']} flights end differently"
        rows.append(["Pipeline in Unreal, slalom, three laps", f"{p3} of {pn}", f"{here} of {r['flights']} <span class='sub'>{note}</span>",
                     chip("matches", "ok") if same and here == p3 else chip("differs", "warn")])  # fmt: skip
    else:
        rows.append(["Pipeline in Unreal, slalom, three laps", f"{p3} of {pn}", pending("results/exp/unreal/base/slalom.json"), ""])
    smoke, ubench = D.get("results/unreal_smoke/smoke.json"), D.get("results/exp/unreal/bench/bench_fps.json")
    ue_note = pending("results/unreal_smoke/smoke.json, results/exp/unreal/bench/bench_fps.json")
    if smoke and ubench:
        best = max(ubench, key=lambda r: r["render_frames_per_s"])
        rest = " and ".join(f"{r['slots']} give {r['render_frames_per_s']:.0f}" for r in ubench if r is not best)
        ue_note = (f"One Unreal instance on a 4090 starts in {smoke['startup_s']:.1f} seconds and runs the closed loop at "
                   f"{smoke['fps_closed_loop']:.1f} frames per second. With {best['slots']} instances the card renders "
                   f"{best['render_frames_per_s']:.0f} frames per second in total, and more instances make it slower: {rest}. "
                   f"The published setup ran 24 instances on six GPUs.")  # fmt: skip
    return f"""
<p class="lede">The published runs used one node with six H100 GPUs and 96 cores. I had a shared workstation with two
RTX 4090s, and after the first evening I stayed on one of them.</p>
<p>The environment is a Python 3.12 virtual environment with JAX 0.12.1 for CUDA 12, Flax, Optax, Crazyflow 0.4.0 and
MuJoCo 4.0.1, plus the Project AirSim Blocks 1.0.1 build of Unreal. The checkpoints come from the two model pages and sit
at the paths the scripts expect. All of it lives in one folder on the data disk. Nothing else on the machine changed.</p>
<h3>The teachers</h3>
<p>Both teachers fly as published. The crash rate under stick noise is a count of rare events, so I call it a match when
the two counts are within two standard errors of each other.</p>
{teachers}
<h3>The students and the pipeline</h3>
{table(["Claim", "Published", "Measured here", ""], rows, wrapfirst=True)}
<h3>What did not carry over as written</h3>
<ul>
<li>The closed-loop test on the synthetic renderer keeps the frames of every flight on the GPU. For 2,048 flights that is
58 GB. A 4090 has 24 GB, so I ran slices of 256 flights and pooled them with a new script,
<code>scripts/pool_stage5.py</code>.</li>
<li>Run steps 3 and 5 of the README called <code>eval_student.py</code> with options it no longer has. They now match
the script.</li>
<li>{ue_note}</li>
<li>I did not retrain the camera students. That needs about 1.3 million Unreal frames and the six-GPU node.</li>
</ul>
"""


def diagnosis(D) -> str:
    base = {c: D.get(f"results/stage4_base/eval_{c}.json") for c in ("perfect", "x1")}
    chart = pending("results/stage4_base")
    if all(base.values()):
        rows = []
        for n in BLOCKS:
            a = base["perfect"]["random"] if n == "random" else base["perfect"]["scenarios"][n]
            b = base["x1"]["random"] if n == "random" else base["x1"]["scenarios"][n]
            rows.append(dict(label=NAMES[n], a=ci(round(a["frac_3_laps"] * a["episodes"]), a["episodes"]),
                             b=ci(round(b["frac_3_laps"] * b["episodes"]), b["episodes"])))  # fmt: skip
        chart = svg.dumbbell(rows, lo=70, hi=100, names=("exact gate corners", "detector noise model"), classes=("blue", "old"),
                             delta=False, label="Three-lap rate of the published pipeline by track", label_w=170)  # fmt: skip
    stats = {(t, c): D.get(f"results/diag/{t}_{c}_stats.json") for t in ("figure8", "slalom", "climb_dive") for c in ("perfect", "x1")}
    trows, f8, sl, cd = [], stats[("figure8", "perfect")], stats[("slalom", "perfect")], stats[("climb_dive", "perfect")]
    for (t, c), s in stats.items():
        if not s:
            continue
        crashes = s["failed"] - s["outcome"].get("time_limit", 0)
        trows.append([
            NAMES[t], "exact corners" if c == "perfect" else "noise model", f"{s['failed']:,}", f"{crashes:,}",
            f"{s['crashes_with_pose_wrong_before']:,} <span class='sub'>{pct(s['crashes_with_pose_wrong_before'] / max(crashes, 1), 0)} of the crashes</span>",
            f"{s['outcome'].get('time_limit', 0):,}", pct(s["index_wrong_at_start_all_flights"], 0), pct(s["index_wrong_at_start_failed"], 0),
        ])  # fmt: skip
    text = ""
    if f8 and sl and cd:
        fw = f8["first_wrong"]
        text = f"""
<h3>The figure-8 goes wrong at the first frame or after the second gate</h3>
<p>Of {f8["failed"]} failed figure-8 flights with exact corners, {fw.get("first_lock", 0)} first showed the next gate in
the wrong place at the first lock, and {fw.get("after_true_pass", 0)} right after a real gate pass.
{f8["gates_before_first_wrong"].get("2", 0)} went wrong after exactly two gates. Half of the failed flights were over
within {f8["t_end_failed_s"]["p50"]:.1f} seconds. The estimator named the wrong list gate at the start in
{pct(f8["index_wrong_at_start_failed"], 0)} of the flights that failed, against {pct(f8["index_wrong_at_start_all_flights"], 0)}
of all flights.</p>
{fig(D.image("results/diag/figure8_perfect_sheet.png", "Top views of twenty failed figure-8 flights"),
     "<b>Twenty failed figure-8 flights, top view, exact gate corners.</b> The path is grey where the belief is right, orange where the estimator names the wrong list gate but shows it in the right place, and red where it shows the next gate somewhere else. Dashed lines run from the drone to the gate it is shown as next. A red cross is the crash. Click to enlarge.", wide=True, frame="pad-s")}
<h3>The climb and dive ends on the ground</h3>
<p>{cd["outcome"].get("ground", 0)} of {cd["failed"]} failed flights hit the ground, and the estimator named the wrong
list gate at the start in {pct(cd["index_wrong_at_start_failed"], 0)} of them. This track has the largest height
differences, 0.8 m to 2.45 m, so a belief that is one gate off also puts the next gate at the wrong height.</p>
<h3>On the slalom the drone stops</h3>
<p>{sl["outcome"].get("time_limit", 0)} of {sl["failed"]} failed slalom flights did not crash. The drone was still in the
air after 30 seconds and had not passed enough gates. {sum(1 for r in sl["rows"] if r["outcome"] == "time_limit" and r["gates"] == 0)}
of them never passed a single gate. In the sheet below those flights are the short orange stubs in front of G4. The next
gate is shown in the right place. The gate after it, the blue square, is not.</p>
{fig(D.image("results/diag/slalom_perfect_sheet.png", "Top views of twenty failed slalom flights"),
     "<b>Twenty failed slalom flights, same drawing.</b> Flights 0, 58 and 140 start in front of G4 and stay there for the whole 30 seconds. The blue dotted line leads from the gate shown as next to the gate shown after it.", wide=True, frame="pad-s")}
"""
    return f"""
<p class="lede">Before changing anything I measured the published policy and estimator on 2,048 flights per track, and
then recorded what the estimator believed at every step of the flights that failed.</p>
{fig(chart, "<b>Three-lap rate of the published pipeline at the noise-model level,</b> 2,048 flights per row, with 95% intervals. Blue is the estimator fed exact gate corners and a noise-free IMU. Grey adds the model of the detector's errors.")}
<p>The blue dots are the surprise. With exact gate corners and a noise-free IMU the pipeline still loses about one flight
in ten on the figure-8, the slalom and the climb and dive. The detector cannot be the cause of those, because it is not
in the loop. Detector noise then roughly doubles the loss on the same three tracks.</p>
<h3>Most crashes follow a wrong belief about the next gate</h3>
<p>For every failed flight I checked whether the gate the estimator showed as next was where the true next gate was,
within 0.5 m or 15% of its distance. A new script, <code>scripts/diag_belief.py</code>, records this.</p>
{table(["Track", "Corners", "Failed of 2,048", "Crashes", "Wrong next gate in the 0.5 s before the crash", "Failed without a crash", "Wrong list gate at the start, all flights", "Same, failed flights"],
       trows, num=(2, 3, 4, 5, 6, 7), wide=True) if trows else pending("results/diag")}
{text}
{callout("<p>The policy flies well on what it is told. In four crashes out of five or more, it had been told the wrong thing shortly before. So I left the policy and the detector alone and went through the estimator.</p>", "good", "Reading")}
"""

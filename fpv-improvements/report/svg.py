"""SVG chart primitives for the report. Every chart is an inline <svg> whose colours come from CSS variables
(light and dark theme), with a `data-tip` attribute on each mark for the hover tooltip."""

from __future__ import annotations

import html
import json
import math

FONT = 12.5  # px, axis and value text


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a proportion k / n."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fmt(v: float, digits: int = 1) -> str:
    s = f"{v:.{digits}f}"
    return s.rstrip("0").rstrip(".") if "." in s and digits > 1 else s


class Lin:
    """Linear scale from a data domain to a pixel range."""

    def __init__(self, d0, d1, r0, r1):
        self.d0, self.d1, self.r0, self.r1 = d0, d1, r0, r1

    def __call__(self, v):
        return self.r0 + (v - self.d0) * (self.r1 - self.r0) / (self.d1 - self.d0)


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    raw = span / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    first = math.ceil(lo / step - 1e-9) * step
    out, v = [], first
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def tick_digits(tk: list[float]) -> int:
    """Fewest decimals that show every tick as it is: a step of 2.5 must not be labelled 0, 2, 5, 8, 10."""
    return next((d for d in (0, 1, 2) if all(abs(t - round(t, d)) < 1e-9 for t in tk)), 2)


def svg(w: int, h: int, body: str, label: str, cls: str = "chart") -> str:
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
            f'preserveAspectRatio="xMidYMid meet">{body}</svg>')  # fmt: skip


def text(x, y, s, cls="ax", anchor="start", extra="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{esc(s)}</text>'


def legend(items: list[tuple[str, str]], x: float, y: float, gap: float = 18) -> str:
    """items: (css class of the swatch, label), laid out in a row."""
    out, cx = [], x
    for cls, label in items:
        out.append(f'<rect x="{cx:.1f}" y="{y - 9:.1f}" width="12" height="12" rx="3" class="{cls}"/>')
        out.append(text(cx + 17, y + 1.5, label, "lg"))
        cx += 17 + 7.0 * len(label) + gap
    return "".join(out)


def dumbbell(rows: list[dict], lo: float = 0.0, hi: float = 100.0, w: int = 760, unit: str = "%",
             names: tuple[str, str] = ("published estimator", "v6 estimator"), label: str = "",
             label_w: int = 150, row_h: int = 40, digits: int = 1, classes: tuple[str, str] = ("old", "new"),
             delta: bool = True, ref_name: str = "") -> str:  # fmt: skip
    """One row per case with two values, each with its 95 % interval. rows: dict(label, a=(value, lo, hi),
    b=(value, lo, hi) or None, note=str or None). ``classes``: colour class of each series.
    A row dict(head=text) is a group heading. A row may carry ``ref`` (a third value drawn as a hollow diamond,
    named ``ref_name`` in the legend, with ``ref_tip`` as its tooltip) and ``right`` (text in place of the value
    column of a row without b)."""
    top, bot, right = 34, 30, 96
    h = top + bot + row_h * len(rows)
    x = Lin(lo, hi, label_w, w - right)
    g = []
    tk = ticks(lo, hi, 6)
    td = tick_digits(tk)
    for t in tk:
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - bot + 4}" class="grid"/>')
        g.append(text(x(t), h - bot + 20, f"{t:.{td}f}{unit}", "ax", "middle"))
    items = [(f"sw-{classes[0]}", names[0])] + ([(f"sw-{classes[1]}", names[1])] if any(r.get("b") for r in rows) else [])
    g.append(legend(items, label_w, 14))
    if ref_name:
        lx = label_w + sum(17 + 7.0 * len(nm) + 18 for _, nm in items) + 6
        g.append(f'<path d="M{lx:.1f},11 l5,-5.5 l5,5.5 l-5,5.5 Z" class="ref"/>')
        g.append(text(lx + 15, 15.5, ref_name, "lg"))
    stripe = 0
    for i, r in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        if r.get("head"):
            g.append(text(0, cy + 9, r["head"], "grp"))
            stripe = 0
            continue
        if stripe % 2 == 0:
            g.append(f'<rect x="0" y="{cy - row_h / 2:.1f}" width="{w}" height="{row_h}" class="zebra"/>')
        stripe += 1
        g.append(text(label_w - 14, cy + 4.5, r["label"], "lbl", "end"))
        a, b = r["a"], r.get("b")
        if r.get("ref") is not None:  # under the dots, so that a dot on the reference value sits inside the diamond
            rx, ry = x(min(max(r["ref"], lo), hi)), cy + (-6 if b else 0)
            rtip = r.get("ref_tip") or f"{ref_name}: {r['ref']:.{digits}f}{unit}"
            g.append(f'<path d="M{rx:.1f},{ry - 9:.1f} l8,9 l-8,9 l-8,-9 Z" class="ref" data-tip="{esc(rtip)}"/>')
        for v, cls, nm, dy in ((a, classes[0], names[0], -6 if b else 0), (b, classes[1], names[1], 6)):
            if v is None:
                continue
            val, vlo, vhi = v
            yy = cy + dy
            g.append(f'<line x1="{x(max(vlo, lo)):.1f}" x2="{x(min(vhi, hi)):.1f}" y1="{yy:.1f}" y2="{yy:.1f}" class="ci ci-{cls}"/>')
            tip = f"{r['label']}, {nm}: {val:.{digits}f}{unit}" + ("" if vlo == vhi else f", 95% interval {vlo:.{digits}f} to {vhi:.{digits}f}")
            g.append(f'<circle cx="{x(min(max(val, lo), hi)):.1f}" cy="{yy:.1f}" r="5.5" class="dot dot-{cls}" data-tip="{esc(tip)}"/>')
        if b:
            d = b[0] - a[0]
            # a difference is painted as a gain or a loss only where the row says it is statistically clear
            cls = ("up" if d > 0 else "down") if delta and r.get("sig", True) and abs(d) >= 0.05 else "flat"
            g.append(text(w - right + 14, cy - 3, f"{a[0]:.{digits}f} → {b[0]:.{digits}f}", "val"))
            g.append(text(w - right + 14, cy + 12, f"{d:+.{digits}f}" + (f"  {r['note']}" if r.get("note") else ""), f"delta {cls}"))
        elif isinstance(r.get("right"), tuple):  # a value and a line under it
            g.append(text(w - right + 14, cy - 3, r["right"][0], "val"))
            g.append(text(w - right + 14, cy + 12, r["right"][1], "delta flat"))
        else:
            g.append(text(w - right + 14, cy + 4.5, r.get("right") or f"{a[0]:.{digits}f}{unit}", "val"))
    return svg(w, h, "".join(g), label)


def diverging(rows: list[dict], w: int = 760, label: str = "", label_w: int = 170, row_h: int = 32,
              names: tuple[str, str] = ("lost", "won")) -> str:  # fmt: skip
    """Two counts per row from a common zero: ``lost`` to the left, ``won`` to the right, on one scale.
    rows: dict(label, won, lost, note)."""
    top, bot, right = 34, 10, 150
    h = top + bot + row_h * len(rows)
    mw, ml = max(r["won"] for r in rows), max(max(r["lost"] for r in rows), 1)
    span = w - right - label_w - 44  # 44 px for the numbers left of the lost bars
    zero = label_w + 44 + span * ml / (ml + mw)
    k = span / (ml + mw)
    g = [legend([("sw-bad", names[0]), ("sw-good", names[1])], label_w, 14),
         f'<line x1="{zero:.1f}" x2="{zero:.1f}" y1="{top - 4}" y2="{h - bot}" class="axis"/>']  # fmt: skip
    for i, r in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        if i % 2 == 0:
            g.append(f'<rect x="0" y="{cy - row_h / 2:.1f}" width="{w}" height="{row_h}" class="zebra"/>')
        g.append(text(label_w - 14, cy + 4.5, r["label"], "lbl", "end"))
        bh = row_h * 0.56
        for key, cls, sign in (("lost", "bad", -1), ("won", "good", 1)):
            v = r[key]
            bw = max(v * k, 1.5 if v else 0)
            x0 = zero if sign > 0 else zero - bw
            tip = f"{r['label']}: {v} flights {names[0] if sign < 0 else names[1]}"
            if v:
                g.append(f'<rect x="{x0:.1f}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" class="bar bar-{cls}" data-tip="{esc(tip)}"/>')
            g.append(text(zero + sign * (bw + 7), cy + 4.5, str(v), "val", "start" if sign > 0 else "end"))
        if r.get("note"):
            g.append(text(w - right + 48, cy + 4.5, r["note"], "ax"))
    return svg(w, h, "".join(g), label)


def waffle(segments: list[tuple[int, str]], cols: int = 50, pitch: float = 8.4, r: float = 3.0, label: str = "") -> str:
    """A grid of dots, one per unit, filled row by row with the segments in order. segments: (count, css class)."""
    n = sum(c for c, _ in segments)
    rows = -(-n // cols)
    w, h = cols * pitch, rows * pitch
    out, i = [], 0
    for count, cls in segments:
        pts = []
        for _ in range(count):
            cx, cy = (i % cols + 0.5) * pitch, (i // cols + 0.5) * pitch
            pts.append(f"M{cx - r:.1f},{cy:.1f}a{r},{r} 0 1,0 {2 * r},0a{r},{r} 0 1,0 {-2 * r},0")
            i += 1
        if pts:
            out.append(f'<path class="wf-{cls}" d="{"".join(pts)}"/>')
    return (f'<svg class="waffle" viewBox="0 0 {w:.0f} {h:.0f}" role="img" aria-label="{esc(label)}" '
            f'preserveAspectRatio="xMidYMid meet">{"".join(out)}</svg>')  # fmt: skip


def hbars(rows: list[dict], hi: float | None = None, w: int = 760, unit: str = "%", label: str = "",
          label_w: int = 190, row_h: int = 30, digits: int = 1) -> str:  # fmt: skip
    """Horizontal bars from zero. rows: dict(label, value, cls='new'|'old'|'bad'|'good', note)."""
    top, bot, right = 8, 26, 90
    hi = hi or max(r["value"] for r in rows) * 1.08
    h = top + bot + row_h * len(rows)
    x = Lin(0, hi, label_w, w - right)
    g = []
    tk = ticks(0, hi, 5)
    for t in tk:
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{h - bot + 4}" class="grid"/>')
        g.append(text(x(t), h - bot + 19, f"{t:.{tick_digits(tk)}f}{unit}", "ax", "middle"))
    for i, r in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        g.append(text(label_w - 12, cy + 4.5, r["label"], "lbl" + (" strong" if r.get("strong") else ""), "end"))
        bw = max(x(r["value"]) - x(0), 1.5)
        tip = f"{r['label']}: {r['value']:.{digits}f}{unit}" + (f". {r['note']}" if r.get("note") else "")
        g.append(f'<rect x="{x(0):.1f}" y="{cy - row_h * 0.31:.1f}" width="{bw:.1f}" height="{row_h * 0.62:.1f}" rx="3" '
                 f'class="bar bar-{r.get("cls", "new")}" data-tip="{esc(tip)}"/>')  # fmt: skip
        g.append(text(x(r["value"]) + 8, cy + 4.5, f"{r['value']:.{digits}f}{unit}", "val"))
    return svg(w, h, "".join(g), label)


def lines(series: list[dict], xlab: str, ylab: str, w: int = 760, h: int = 330, ylo: float | None = None,
          yhi: float | None = None, xlo: float | None = None, xhi: float | None = None, label: str = "",
          yunit: str = "", zero_line: bool = False, ydigits: int = 0) -> str:  # fmt: skip
    """Line chart. series: dict(name, cls, x=[...], y=[...], band=(lo[...], hi[...]) or None)."""
    left, right, top, bot = 62, 22, 34, 46
    xs = [v for s in series for v in s["x"]]
    ys = [v for s in series for v in s["y"]] + [v for s in series if s.get("band") for b in s["band"] for v in b]
    xlo, xhi = (min(xs) if xlo is None else xlo), (max(xs) if xhi is None else xhi)
    ylo, yhi = (min(ys) if ylo is None else ylo), (max(ys) if yhi is None else yhi)
    X, Y = Lin(xlo, xhi, left, w - right), Lin(ylo, yhi, h - bot, top)
    g = []
    tk = ticks(ylo, yhi, 5)
    td = max(ydigits, tick_digits(tk))
    for t in tk:
        g.append(f'<line x1="{left}" x2="{w - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>')
        g.append(text(left - 9, Y(t) + 4, f"{t:.{td}f}{yunit}", "ax", "end"))
    for t in ticks(xlo, xhi, 6):
        g.append(text(X(t), h - bot + 19, fmt(t, 2), "ax", "middle"))
    if zero_line and ylo < 0 < yhi:
        g.append(f'<line x1="{left}" x2="{w - right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" class="axis"/>')
    g.append(text((left + w - right) / 2, h - 8, xlab, "axt", "middle"))
    g.append(f'<text x="15" y="{(top + h - bot) / 2:.1f}" class="axt" text-anchor="middle" '
             f'transform="rotate(-90 15 {(top + h - bot) / 2:.1f})">{esc(ylab)}</text>')  # fmt: skip
    clip = lambda v: min(max(v, ylo), yhi)  # noqa: E731
    for s in series:
        if s.get("band"):
            lo_, hi_ = s["band"]
            pts = [f"{X(a):.1f},{Y(clip(b)):.1f}" for a, b in zip(s["x"], hi_)] + \
                  [f"{X(a):.1f},{Y(clip(b)):.1f}" for a, b in zip(reversed(s["x"]), reversed(lo_))]  # fmt: skip
            g.append(f'<polygon points="{" ".join(pts)}" class="band band-{s["cls"]}"/>')
    for s in series:
        pts = " ".join(f"{X(a):.1f},{Y(clip(b)):.1f}" for a, b in zip(s["x"], s["y"]))
        g.append(f'<polyline points="{pts}" class="line line-{s["cls"]}" fill="none"/>')
        if s.get("dots"):
            for a, b in zip(s["x"], s["y"]):
                tip = f"{s['name']}: {b:.{max(ydigits, 1)}f}{yunit} at {fmt(a, 2)}"
                g.append(f'<circle cx="{X(a):.1f}" cy="{Y(clip(b)):.1f}" r="3.6" class="dot dot-{s["cls"]}" data-tip="{esc(tip)}"/>')
    g.append(legend([(f"sw-{s['cls']}", s["name"]) for s in series], left, 14))
    return svg(w, h, "".join(g), label)


def columns(items: list[dict], w: int = 760, h: int = 320, unit: str = "%", label: str = "", yhi: float | None = None,
            digits: int = 1, ylab: str = "") -> str:  # fmt: skip
    """Vertical bars in order (cumulative steps). items: dict(label, value, cls, sub)."""
    top, bot, right = 18, 66, 12
    yhi = yhi or max(i["value"] for i in items) * 1.14
    tk = ticks(0, yhi, 5)
    td = tick_digits(tk)
    left = 58 + 12 * td  # room for the decimals beside the axis title
    Y = Lin(0, yhi, h - bot, top)
    slot = (w - left - right) / len(items)
    g = []
    for t in tk:
        g.append(f'<line x1="{left}" x2="{w - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>')
        g.append(text(left - 9, Y(t) + 4, f"{t:.{td}f}{unit}", "ax", "end"))
    if ylab:
        g.append(f'<text x="14" y="{(top + h - bot) / 2:.1f}" class="axt" text-anchor="middle" '
                 f'transform="rotate(-90 14 {(top + h - bot) / 2:.1f})">{esc(ylab)}</text>')  # fmt: skip
    for i, it in enumerate(items):
        cx = left + slot * (i + 0.5)
        bw = min(slot * 0.62, 64)
        y0 = Y(it["value"])
        tip = f"{it['label']}: {it['value']:.{digits}f}{unit}" + (f". {it['sub']}" if it.get("sub") else "")
        g.append(f'<rect x="{cx - bw / 2:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{max(Y(0) - y0, 1.5):.1f}" rx="3" '
                 f'class="bar bar-{it.get("cls", "new")}" data-tip="{esc(tip)}"/>')  # fmt: skip
        g.append(text(cx, y0 - 7, f"{it['value']:.{digits}f}", "val", "middle"))
        for j, part in enumerate(str(it["label"]).split("\n")):
            g.append(text(cx, h - bot + 18 + 15 * j, part, "lbl small", "middle"))
    return svg(w, h, "".join(g), label)


def stacked(rows: list[dict], keys: list[tuple[str, str, str]], w: int = 760, label: str = "", label_w: int = 190,
            row_h: int = 34, total: float | None = None, unit: str = "") -> str:  # fmt: skip
    """Stacked horizontal bars. rows: dict(label, <key>: value...); keys: (key, css class, legend label)."""
    top, bot, right = 34, 26, 30
    total = total or max(sum(r.get(k, 0) for k, _, _ in keys) for r in rows)
    h = top + bot + row_h * len(rows)
    x = Lin(0, total, label_w, w - right)
    g = [legend([(c, lab) for _, c, lab in keys], label_w, 14)]
    tk = ticks(0, total, 5)
    for t in tk:
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 4}" y2="{h - bot + 4}" class="grid"/>')
        g.append(text(x(t), h - bot + 19, f"{t:.{tick_digits(tk)}f}{unit}", "ax", "middle"))
    for i, r in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        g.append(text(label_w - 12, cy + 4.5, r["label"], "lbl", "end"))
        acc = 0.0
        for k, c, lab in keys:
            v = r.get(k, 0)
            if v <= 0:
                continue
            tip = f"{r.get('name', r['label'])}, {lab}: {fmt(v, 1)}{unit}"
            g.append(f'<rect x="{x(acc):.1f}" y="{cy - row_h * 0.3:.1f}" width="{max(x(acc + v) - x(acc) - 1, 1):.1f}" '
                     f'height="{row_h * 0.6:.1f}" class="{c}" data-tip="{esc(tip)}"/>')  # fmt: skip
            if x(acc + v) - x(acc) > 30:
                g.append(text((x(acc) + x(acc + v)) / 2, cy + 4.5, fmt(v, 0), "inbar", "middle"))
            acc += v
    return svg(w, h, "".join(g), label)


def track_map(tr: dict, w: int = 240, h: int = 205, title: str = "", pad: float = 1.25, highlight: int | None = None,
              ghost: dict | None = None, show_path: bool = True, sub: str = "", heights: bool = False,
              label_side: float = 1.0, legs: list[tuple[int, int, str]] | None = None) -> str:  # fmt: skip
    """Top view of a six-gate track: gates as bars across the travel direction with a tick pointing along it,
    numbered in course order, with one lap of a smooth path. ``ghost``: a second track drawn as a grey halo with
    primed labels. ``heights``: gate heights in the labels. ``legs``: (from gate, to gate, colour class) straight
    connections drawn under the gates."""
    pos, yaw = tr["pos"], tr["yaw"]
    allp = [p[:2] for p in pos] + ([p[:2] for p in tr["path"]] if show_path else []) + ([p[:2] for p in ghost["pos"]] if ghost else [])
    x0, x1 = min(p[0] for p in allp) - pad, max(p[0] for p in allp) + pad
    y0, y1 = min(p[1] for p in allp) - pad, max(p[1] for p in allp) + pad
    head = (44 if sub else 30) if title else 6
    s = min(w / (x1 - x0), (h - head) / (y1 - y0))
    ox, oy = (w - s * (x1 - x0)) / 2, head + (h - head - s * (y1 - y0)) / 2
    X = lambda v: ox + (v - x0) * s  # noqa: E731
    Y = lambda v: oy + (y1 - v) * s  # noqa: E731
    g = []
    if title:
        g.append(text(w / 2, 15, title, "maptitle", "middle"))
        if sub:
            g.append(text(w / 2, 28, sub, "ax", "middle"))
    if show_path:
        pts = " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in tr["path"])
        g.append(f'<polyline points="{pts}" class="course" fill="none"/>')
    for i, j, cls in legs or []:
        g.append(f'<line x1="{X(pos[i][0]):.1f}" y1="{Y(pos[i][1]):.1f}" x2="{X(pos[j][0]):.1f}" y2="{Y(pos[j][1]):.1f}" class="leg leg-{cls}"/>')

    def gates(t, cls, primed):
        for i, (p, a) in enumerate(zip(t["pos"], t["yaw"])):
            hw = 0.36  # half the outer width of a gate
            dx, dy = -math.sin(a) * hw, math.cos(a) * hw
            c = cls + (" target" if highlight == i and not primed else "")
            g.append(f'<line x1="{X(p[0] - dx):.1f}" y1="{Y(p[1] - dy):.1f}" x2="{X(p[0] + dx):.1f}" y2="{Y(p[1] + dy):.1f}" class="{c}"/>')
            tx, ty = math.cos(a) * 0.55, math.sin(a) * 0.55
            g.append(f'<line x1="{X(p[0]):.1f}" y1="{Y(p[1]):.1f}" x2="{X(p[0] + tx):.1f}" y2="{Y(p[1] + ty):.1f}" class="{c} tick" '
                     f'marker-end="url(#{"arrg" if primed else "arr"})"/>')  # fmt: skip
            if primed:
                continue
            # the label sits behind the gate on its left (label_side -1: right); a ghost gate that lands on this
            # gate is named below it
            off = label_side * (1.3 if heights or ghost else 0.95)
            nx = p[0] - math.cos(a) * 0.15 - math.sin(a) * off
            ny = p[1] - math.sin(a) * 0.15 + math.cos(a) * off
            lab = f"G{i + 1}" + (f"  {p[2]:.2f} m" if heights else "")
            twin = None
            if ghost:
                d, j = min((math.hypot(q[0] - p[0], q[1] - p[1]), j) for j, q in enumerate(ghost["pos"]))
                twin = j if d < 0.6 else None
            g.append(text(X(nx), Y(ny) + (4 if twin is None else -2), lab, "gnum", "middle"))
            if twin is not None:
                lab2 = f"G{twin + 1}′" + (f"  {ghost['pos'][twin][2]:.2f} m" if heights else "")
                g.append(text(X(nx), Y(ny) + 10, lab2, "gnum ghostnum", "middle"))

    if ghost:
        gates(ghost, "gate ghost", True)
    gates(tr, "gate", False)
    defs = ('<defs><marker id="arr" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            '<path d="M0,0.8 L7,4 L0,7.2 z" class="arrhead"/></marker>'
            '<marker id="arrg" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            '<path d="M0,0.8 L7,4 L0,7.2 z" class="arrhead ghost"/></marker></defs>')  # fmt: skip
    return svg(w, h, defs + "".join(g), f"Top view of the {title or 'track'}", "chart map")


def replay(data: dict, rid: str, w: int = 470, h: int = 350) -> str:
    """Two synchronised top views of one episode: static track and labels here, the moving parts are driven by
    app.js from the JSON embedded next to them (the drone, its trail, the gate it is shown as next)."""
    gates = data["gates"]
    pts = [p[:2] for p in gates["pos"]] + [(x, y) for p in data["panels"] for x, y in zip(p["x"], p["y"])]
    x0, x1 = min(p[0] for p in pts) - 1.3, max(p[0] for p in pts) + 1.3
    y0, y1 = min(p[1] for p in pts) - 1.3, max(p[1] for p in pts) + 1.3
    s = min(w / (x1 - x0), h / (y1 - y0))
    ox, oy = (w - s * (x1 - x0)) / 2, (h - s * (y1 - y0)) / 2
    X = lambda v: ox + (v - x0) * s  # noqa: E731
    Y = lambda v: oy + (y1 - v) * s  # noqa: E731
    static = ['<defs><marker id="arr" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
              '<path d="M0,0.8 L7,4 L0,7.2 z" class="arrhead"/></marker></defs>']  # fmt: skip
    for i, (p, a) in enumerate(zip(gates["pos"], gates["yaw"])):
        dx, dy = -math.sin(a) * 0.36, math.cos(a) * 0.36
        static.append(f'<line x1="{X(p[0] - dx):.1f}" y1="{Y(p[1] - dy):.1f}" x2="{X(p[0] + dx):.1f}" y2="{Y(p[1] + dy):.1f}" class="gate" data-gate="{i}"/>')
        static.append(f'<line x1="{X(p[0]):.1f}" y1="{Y(p[1]):.1f}" x2="{X(p[0] + math.cos(a) * 0.55):.1f}" y2="{Y(p[1] + math.sin(a) * 0.55):.1f}" '
                      f'class="gate tick" marker-end="url(#arr)"/>')  # fmt: skip
        nx, ny = p[0] - math.cos(a) * 0.15 - math.sin(a) * 0.95, p[1] - math.sin(a) * 0.15 + math.cos(a) * 0.95
        static.append(text(X(nx), Y(ny) + 4, f"G{i + 1}", "gnum", "middle"))
    moving = ('<path class="trail ok" fill="none"/><path class="trail bad" fill="none"/><line class="link"/><line class="sight"/>'
              '<rect class="shown" width="11" height="11" rx="2"/><circle class="shown2" r="3.2"/>'
              '<g class="drone"><circle r="5.2"/><line x1="0" y1="0" x2="11" y2="0"/></g><g class="crash" visibility="hidden">'
              '<path d="M-6,-6 L6,6 M-6,6 L6,-6"/></g>')  # fmt: skip
    panels = "".join(
        f'<div class="rp" data-panel="{k}"><div class="rphead"><b>{esc(p["name"])}</b><span class="rpstate"></span></div>'
        + svg(w, h, "".join(static) + moving, f"Top view of the flight, {p['name']}", "chart map replaymap") + "</div>"
        for k, p in enumerate(data["panels"])
    )
    payload = json.dumps(dict(data, view=dict(x0=x0, y1=y1, s=s, ox=ox, oy=oy)), separators=(",", ":"))
    return (f'<div class="replay" id="{rid}"><div class="rpgrid">{panels}</div><div class="rpctl">'
            f'<button type="button" class="tool rpplay">Play</button><input type="range" class="rpseek" min="0" max="1000" value="0" '
            f'aria-label="Time in the flight"><span class="rptime">0.0 s</span></div>'
            f'<script type="application/json">{payload}</script></div>')  # fmt: skip

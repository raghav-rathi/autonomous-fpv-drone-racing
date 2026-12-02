"""Shared helpers and constants for the report sections."""

from __future__ import annotations

import functools
import html
import re
import subprocess
import sys
from pathlib import Path

import svg

NAMES = {
    "random": "Random tracks", "circuit": "Circuit", "clockwise": "Clockwise", "figure8": "Figure-8",
    "slalom": "Slalom", "climb_dive": "Climb and dive", "sprint_hairpin": "Sprint into a hairpin", "split_s": "Split-S",
}  # fmt: skip
LAYOUTS = ["circuit", "clockwise", "figure8", "slalom", "climb_dive", "sprint_hairpin"]
BLOCKS = ["random"] + LAYOUTS

# Numbers quoted from the repository README (fpv-racing/README.md at the tag published).
PUBLISHED = dict(
    teacher_tracks={  # three-lap rate, lap time [s], crashes per flight-minute with stick noise 0.2
        "circuit": (100.0, 4.73, 0.009), "clockwise": (100.0, 4.70, 0.008), "figure8": (100.0, 6.71, 0.059),
        "slalom": (100.0, 6.21, 0.025), "climb_dive": (100.0, 5.07, 0.024), "sprint_hairpin": (100.0, 5.41, 0.036),
        "random": (100.0, 5.92, 0.039),
    },
    circuit_teacher=dict(three_laps=100.0, lap=4.59, noise_crashes=0.04),
    student=dict(three_laps=95.8, n=192, crashes=4.2, lap=4.60),
    five_frame={  # track: (trained on it, three laps %, n, crashes %, lap s)
        "figure8": (True, 100.0, 96, 0.0, 6.74), "climb_dive": (True, 100.0, 96, 0.0, 5.10),
        "circuit": (False, 91.7, 48, 10.4, 4.97), "slalom": (False, 79.2, 48, 27.1, 6.62),
        "clockwise": (False, 72.9, 48, 33.3, 5.10), "sprint_hairpin": (False, 35.4, 48, 72.9, 6.44),
    },
    pipeline=dict(
        unreal_slalom=(20, 24, 1, 6.71), unreal_split_s=(23, 24, 1, 4.67),
        synth_random=dict(three_laps=93.8, crashes=4.6, lap=6.14, n=2048),
        synth_named=dict(mean=92.5, lo=85.2, hi=98.7, crashes=5.9, n=2048),
        cnn_no_green=27.7, cnn_green=70.0, detector_before=74.2, detector_after=99.87, step_ms=2.2,
    ),
)  # fmt: skip


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def pct(v: float, digits: int = 1) -> str:
    return f"{100 * v:.{digits}f}%"


def fig(inner: str, caption: str, wide: bool = False, frame: str = "") -> str:
    return (f'<figure class="{"wide" if wide else ""}"><div class="frame {frame}">{inner}</div>'
            f"<figcaption>{caption}</figcaption></figure>")  # fmt: skip


def table(head: list[str], rows: list[list], num: tuple[int, ...] = (), wide: bool = False, total_last: bool = False,
          wrapfirst: bool = False, compact: bool = False) -> str:  # fmt: skip
    th = "".join(f'<th class="{"num" if i in num else ""}">{h}</th>' for i, h in enumerate(head))
    trs = []
    for j, r in enumerate(rows):
        tds = "".join(f'<td class="{"num" if i in num else ""}">{c}</td>' for i, c in enumerate(r))
        trs.append(f'<tr class="{"total" if total_last and j == len(rows) - 1 else ""}">{tds}</tr>')
    cls = "tablewrap" + (" wide" if wide else "") + (" wrapfirst" if wrapfirst else "") + (" compact" if compact else "")
    return f'<div class="{cls}"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def callout(body: str, kind: str = "", head: str = "") -> str:
    h = f'<p class="h">{head}</p>' if head else ""
    return f'<div class="callout {kind}">{h}{body}</div>'


def pending(what: str) -> str:
    return f'<div class="pending">pending: {esc(what)}</div>'


def chip(text: str, kind: str = "mute") -> str:
    return f'<span class="chip {kind}">{text}</span>'


def ci(k: int, n: int) -> tuple[float, float, float]:
    """(value, lo, hi) in percent for k of n."""
    lo, hi = svg.wilson(k, n)
    return 100 * k / n, 100 * lo, 100 * hi


@functools.cache
def test_count() -> int:
    """Tests that pytest collects in the repository's tests/ folder, counted now rather than quoted. Runs the
    interpreter of the build, which has pytest."""
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=root / "fpv-racing", capture_output=True, text=True).stdout  # fmt: skip
    m = re.search(r"(\d+) tests? collected", out)
    if not m:
        raise RuntimeError(f"could not count the tests: {out[-300:]}")
    return int(m.group(1))

"""Build a report page: one self-contained HTML file from the result files.

    fpv-improvements/.venv-test/bin/python fpv-improvements/report/build.py [--page report|compare] [--draft]

``report`` (content.py) is the full account, ``compare`` (compare.py) the published work and this work side by side.
Every number in the text is read from a result file under fpv-improvements/ (results/, tests/, report/data/) or is a
published number quoted from the repository README (common.PUBLISHED). Without --draft a missing result file is an
error; with it the section shows a dashed "pending" box instead.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # fpv-improvements/
REPO = ROOT.parent / "fpv-racing"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))

PAGES = {"report": ("content", "fpv-racing-report.html"), "compare": ("compare", "fpv-racing-comparison.html")}


def _load(p: Path):
    """A JSON file, or the list of records of a JSON Lines file (.jsonl)."""
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return json.loads(p.read_text())


class Data:
    """Result files by short name; `get` returns None for a missing file in draft mode and raises otherwise."""

    def __init__(self, draft: bool, out_dir: Path):
        self.draft, self.missing, self.out_dir = draft, [], out_dir

    def path(self, rel: str) -> Path:
        return ROOT / rel

    def get(self, rel: str):
        p = self.path(rel)
        if not p.exists():
            self.missing.append(rel)
            if self.draft:
                return None
            raise FileNotFoundError(f"result file missing: {p} (use --draft to build without it)")
        return _load(p)

    def opt(self, rel: str):
        """An input a section can do without: its JSON, or None when the file is not there (never an error)."""
        p = self.path(rel)
        return _load(p) if p.exists() else None

    def image(self, rel: str, alt: str) -> str:
        p = self.path(rel)
        if not p.exists():
            self.missing.append(rel)
            if self.draft:
                return f'<div class="pending">pending image: {rel}</div>'
            raise FileNotFoundError(p)
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}[p.suffix[1:].lower()]
        return f'<img alt="{alt}" loading="lazy" src="data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}">'

    def video(self, rel: str, label: str, poster: str | None = None) -> str:
        """A short video carried inside the HTML as a data URI, so the report stays one file. ``poster``: a still that
        shows before play and in print."""
        p = self.path(rel)
        if not p.exists():
            self.missing.append(rel)
            if self.draft:
                return f'<div class="pending">pending video: {rel}</div>'
            raise FileNotFoundError(p)
        still = ""
        if poster and self.path(poster).exists():
            still = f' poster="data:image/jpeg;base64,{base64.b64encode(self.path(poster).read_bytes()).decode()}"'
        return (f'<video controls muted loop playsinline preload="metadata" aria-label="{label}"{still} '
                f'src="data:video/mp4;base64,{base64.b64encode(p.read_bytes()).decode()}"></video>')  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="report", choices=sorted(PAGES))
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    module, name = PAGES[args.page]
    content = importlib.import_module(module)
    args.out = args.out or str(HERE / "out" / name)
    D = Data(args.draft, Path(args.out).resolve().parent)
    sections = content.sections(D)
    toc = "".join(f'<li><a href="#{sid}">{title}</a></li>' for sid, title, _ in sections)
    body = "".join(f'<section id="{sid}"><h2><span class="n">{i + 1:02d}</span>{title}</h2>{html}</section>'
                   for i, (sid, title, html) in enumerate(sections))  # fmt: skip
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{content.TITLE_PLAIN}</title>
<style>{(HERE / "style.css").read_text()}</style>
</head>
<body>
<div id="progress"></div>
{content.hero(D)}
<div class="shell">
<nav class="toc" aria-label="Contents">
<p class="t">Contents</p>
<ol>{toc}</ol>
<div class="tools"><button class="tool" id="theme" type="button">Light / dark</button><button class="tool" id="print" type="button">Print</button></div>
</nav>
<main>
{body}
<footer>{content.footer(D)}</footer>
</main>
</div>
<div id="tip" role="tooltip"></div>
<div id="lightbox"></div>
<script>{(HERE / "app.js").read_text()}</script>
</body>
</html>
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"wrote {out} ({len(page) / 1e6:.2f} MB), {len(sections)} sections")
    if D.missing:
        print("missing inputs:", *sorted(set(D.missing)), sep="\n  ")


if __name__ == "__main__":
    main()

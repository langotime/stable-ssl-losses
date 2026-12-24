#!/usr/bin/env python3
"""Generate clean, minimal light and dark README hero figures (1280x600)
comparing SIGReg (LeJEPA) and zero-sweep MMSE-LW across Images, Time Series, and Text.

All plotted scores are read directly from archived benchmark files in benchmarks/.
"""

from __future__ import annotations

import csv
import gzip
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VISION_CSV = ROOT / "benchmarks" / "reference" / "task_vs_modality_vision_runs.csv"
TEXT_CSV = ROOT / "benchmarks" / "reference" / "text_sensitivity.csv"
TS_READOUTS_GZ = ROOT / "benchmarks" / "timeseries" / "results" / "readouts.csv.gz"
ASSETS_DIR = ROOT / "assets"

LIGHT_SVG = ASSETS_DIR / "ssl_loss_hero_light.svg"
LIGHT_PNG = ASSETS_DIR / "ssl_loss_hero_light.png"
DARK_SVG = ASSETS_DIR / "ssl_loss_hero_dark.svg"
DARK_PNG = ASSETS_DIR / "ssl_loss_hero_dark.png"

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
)


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    card_bg: str
    card_border: str
    panel_bg: str
    panel_border: str
    bar_track: str
    title: str
    subtitle: str
    label: str
    muted: str
    mmse_color: str
    mmse_pill_bg: str
    mmse_pill_fg: str
    sigreg_color: str
    sigreg_pill_bg: str
    sigreg_pill_fg: str


LIGHT = Theme(
    name="light",
    bg="#F8FAFC",
    card_bg="#FFFFFF",
    card_border="#E2E8F0",
    panel_bg="#F8FAFC",
    panel_border="#E2E8F0",
    bar_track="#E2E8F0",
    title="#0F172A",
    subtitle="#475569",
    label="#0F172A",
    muted="#64748B",
    mmse_color="#0D9488",
    mmse_pill_bg="#CCFBF1",
    mmse_pill_fg="#0F766E",
    sigreg_color="#D97706",
    sigreg_pill_bg="#FEF3C7",
    sigreg_pill_fg="#B45309",
)

DARK = Theme(
    name="dark",
    bg="#0D1117",
    card_bg="#161B22",
    card_border="#30363D",
    panel_bg="#0D1117",
    panel_border="#30363D",
    bar_track="#21262D",
    title="#F0F6FC",
    subtitle="#8B949E",
    label="#F0F6FC",
    muted="#8B949E",
    mmse_color="#2DD4BF",
    mmse_pill_bg="#134E4A",
    mmse_pill_fg="#5EEAD4",
    sigreg_color="#F59E0B",
    sigreg_pill_bg="#78350F",
    sigreg_pill_fg="#FDE68A",
)


@dataclass(frozen=True)
class DomainCard:
    domain: str
    metric_label: str
    sigreg: float
    mmse: float


def _load_vision() -> dict[str, float]:
    out: dict[str, float] = {}
    with VISION_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["run_ref"]] = float(row["last4_lin_acc_pct"])
    return out


def _load_text() -> dict[str, float]:
    out: dict[str, float] = {}
    with TEXT_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["reference"]] = float(row["extended_pct"])
    return out


def _load_ts_ucr() -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    with gzip.open(TS_READOUTS_GZ, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["feature"] == "L8" and row["task"].startswith("ucr_"):
                buckets.setdefault(row["run"], []).append(float(row["accuracy_fraction"]) * 100.0)
    out: dict[str, float] = {}
    for run, vals in buckets.items():
        if len(vals) != 12:
            raise ValueError(f"Expected 12 UCR datasets for {run}, got {len(vals)}")
        out[run] = sum(vals) / len(vals)
    return out


def load_cards() -> tuple[DomainCard, ...]:
    vision = _load_vision()
    text = _load_text()
    ts = _load_ts_ucr()

    def mean_of(mapping: dict[str, float], keys: tuple[str, ...]) -> float:
        missing = [k for k in keys if k not in mapping]
        if missing:
            raise ValueError(f"Missing expected benchmark keys: {missing}")
        return sum(mapping[k] for k in keys) / len(keys)

    return (
        DomainCard(
            domain="Images",
            metric_label="ImageNette · linear acc",
            sigreg=mean_of(
                vision,
                ("imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"),
            ),
            mmse=mean_of(
                vision,
                ("imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"),
            ),
        ),
        DomainCard(
            domain="Time Series",
            metric_label="12 UCR datasets · acc",
            sigreg=mean_of(ts, ("42-sigreg-mixed", "43-sigreg-mixed")),
            mmse=mean_of(ts, ("42-mmse_lw-mixed", "43-mmse_lw-mixed")),
        ),
        DomainCard(
            domain="Text",
            metric_label="Cross-modal · Recall@10",
            sigreg=mean_of(text, ("text-paramfree-sweep/warm-sigreg-hist-bn-b128-s42",)),
            mmse=mean_of(text, ("text-paramfree-sweep/warm-mmse-lw-bn-b128-s42",)),
        ),
    )


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg: str,
    fg: str,
    font_size: float = 16.0,
) -> str:
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.35
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" fill="{bg}"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-size="{font_size}" '
        f'font-weight="700" fill="{fg}">{escape(text)}</text>'
    )


def _render_card(theme: Theme, card: DomainCard, x: float, y: float, w: float, h: float) -> str:
    mmse_wins = card.mmse >= card.sigreg
    accent = theme.mmse_color if mmse_wins else theme.sigreg_color
    pill_bg = theme.mmse_pill_bg if mmse_wins else theme.sigreg_pill_bg
    pill_fg = theme.mmse_pill_fg if mmse_wins else theme.sigreg_pill_fg
    delta = abs(card.mmse - card.sigreg)
    winner_txt = f"MMSE-LW  +{delta:.1f} pp" if mmse_wins else f"SIGReg  +{delta:.1f} pp"

    # Put the winner bar first inside each card so visual hierarchy is effortless
    if mmse_wins:
        bars = [
            ("MMSE-LW", card.mmse, theme.mmse_color, True),
            ("SIGReg", card.sigreg, theme.sigreg_color, False),
        ]
    else:
        bars = [
            ("SIGReg", card.sigreg, theme.sigreg_color, True),
            ("MMSE-LW", card.mmse, theme.mmse_color, False),
        ]

    pad = 28.0
    bar_w = w - 2 * pad
    bar_h = 16.0
    clip_id = f"clip_{card.domain.lower().replace(' ', '_')}"

    parts = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="16" '
        f'fill="{theme.panel_bg}" stroke="{theme.panel_border}" stroke-width="1.5"/>',
        f'<clipPath id="{clip_id}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="16"/></clipPath>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="6" fill="{accent}" clip-path="url(#{clip_id})"/>',
        # Domain title & metric
        f'<text x="{x + pad:.1f}" y="{y + 52:.1f}" font-size="26" font-weight="800" '
        f'letter-spacing="-0.4" fill="{theme.label}">{escape(card.domain)}</text>',
        f'<text x="{x + pad:.1f}" y="{y + 78:.1f}" font-size="15" font-weight="500" '
        f'fill="{theme.muted}">{escape(card.metric_label)}</text>',
    ]

    by = y + 132.0
    for name, val, col, is_winner in bars:
        fill_w = max(8.0, bar_w * (val / 100.0))
        val_weight = "800" if is_winner else "600"
        name_fill = theme.label if is_winner else theme.muted
        bar_opacity = "1.0" if is_winner else "0.55"

        parts.append(
            f'<text x="{x + pad:.1f}" y="{by:.1f}" font-size="17" font-weight="700" '
            f'fill="{name_fill}">{escape(name)}</text>'
        )
        parts.append(
            f'<text x="{x + w - pad:.1f}" y="{by:.1f}" text-anchor="end" font-size="22" '
            f'font-weight="{val_weight}" fill="{col}">{val:.1f}%</text>'
        )
        # Track & filled bar
        parts.append(
            f'<rect x="{x + pad:.1f}" y="{by + 12:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'rx="{bar_h / 2:.1f}" fill="{theme.bar_track}"/>'
        )
        parts.append(
            f'<rect x="{x + pad:.1f}" y="{by + 12:.1f}" width="{fill_w:.1f}" height="{bar_h:.1f}" '
            f'rx="{bar_h / 2:.1f}" fill="{col}" fill-opacity="{bar_opacity}"/>'
        )
        by += 82.0

    # Winner pill at bottom of card
    parts.append(_pill(x + pad, y + h - 62, bar_w, 38, winner_txt, pill_bg, pill_fg, font_size=16.5))
    return "\n  ".join(parts)


def build_svg(theme: Theme, cards: tuple[DomainCard, ...]) -> str:
    w, h = 1280, 580
    card_w = 368.0
    card_h = 376.0
    gap = 24.0
    x0 = (w - (3 * card_w + 2 * gap)) / 2
    y0 = 152.0

    rendered_cards = [
        _render_card(theme, card, x0 + idx * (card_w + gap), y0, card_w, card_h)
        for idx, card in enumerate(cards)
    ]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <style>
      text {{
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Segoe UI", Helvetica, Arial, sans-serif;
      }}
    </style>
  </defs>

  <!-- Outer Canvas -->
  <rect width="{w}" height="{h}" fill="{theme.bg}"/>

  <!-- Inner Frame -->
  <rect x="24" y="20" width="{w - 48}" height="{h - 40}" rx="20" fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.5"/>

  <!-- Header -->
  <text x="64" y="78" font-size="36" font-weight="800" letter-spacing="-0.7" fill="{theme.title}">No single SSL loss wins everywhere.</text>
  <text x="64" y="114" font-size="18.5" font-weight="500" fill="{theme.subtitle}">SIGReg (LeJEPA) vs. zero-sweep MMSE-LW across modalities</text>

  <!-- Minimal Color Key (top right) -->
  <circle cx="{w - 282}" cy="108" r="6.5" fill="{theme.sigreg_color}"/>
  <text x="{w - 268}" y="114" font-size="16" font-weight="700" fill="{theme.sigreg_color}">SIGReg</text>
  <circle cx="{w - 178}" cy="108" r="6.5" fill="{theme.mmse_color}"/>
  <text x="{w - 164}" y="114" font-size="16" font-weight="700" fill="{theme.mmse_color}">MMSE-LW</text>

  <!-- Three Domain Cards -->
  {chr(10).join("  " + c for c in rendered_cards)}
</svg>
"""


def find_chrome() -> str | None:
    for cand in CHROME_CANDIDATES:
        if Path(cand).is_file():
            return cand
        found = shutil.which(cand)
        if found:
            return found
    return None


def render_png(svg_path: Path, png_path: Path) -> None:
    chrome = find_chrome()
    if not chrome:
        raise RuntimeError("No Chrome/Chromium binary found to rasterize SVG to PNG.")
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;width:1280px;height:580px;overflow:hidden;background:transparent;}"
        "img{display:block;width:1280px;height:580px;}</style></head>"
        f"<body><img src='{svg_path.resolve().as_uri()}'></body></html>"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--window-size=1280,580",
                f"--screenshot={png_path.resolve()}",
                tmp_path.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    cards = load_cards()
    for theme, svg_path, png_path in (
        (LIGHT, LIGHT_SVG, LIGHT_PNG),
        (DARK, DARK_SVG, DARK_PNG),
    ):
        svg_path.write_text(build_svg(theme, cards), encoding="utf-8")
        render_png(svg_path, png_path)
        print(f"Wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")
    for c in cards:
        print(f"  {c.domain:12s} | SIGReg={c.sigreg:5.2f}% | MMSE-LW={c.mmse:5.2f}% | delta={c.mmse - c.sigreg:+6.2f} pp")


if __name__ == "__main__":
    main()

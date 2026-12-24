#!/usr/bin/env python3
"""Generate light and dark README hero figures (1280x640 slopegraph) from benchmark CSV data."""

from __future__ import annotations

import csv
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "benchmarks" / "reference" / "task_vs_modality_vision_runs.csv"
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
    title: str
    subtitle: str
    axis_label: str
    axis_sub: str
    grid: str
    rail: str
    tick: str
    mmse_line: str
    mmse_pill_bg: str
    mmse_pill_fg: str
    sg_line: str
    sg_pill_bg: str
    sg_pill_fg: str
    sub_callout: str
    footer_bg: str
    footer_fg: str
    footer_brand: str
    dot_stroke: str


LIGHT = Theme(
    name="light",
    bg="#F8FAFC",
    card_bg="#FFFFFF",
    card_border="#E2E8F0",
    title="#0F172A",
    subtitle="#475569",
    axis_label="#0F172A",
    axis_sub="#64748B",
    grid="#E2E8F0",
    rail="#CBD5E1",
    tick="#64748B",
    mmse_line="#0D9488",
    mmse_pill_bg="#CCFBF1",
    mmse_pill_fg="#0F766E",
    sg_line="#D97706",
    sg_pill_bg="#FEF3C7",
    sg_pill_fg="#B45309",
    sub_callout="#64748B",
    footer_bg="#F1F5F9",
    footer_fg="#475569",
    footer_brand="#64748B",
    dot_stroke="#FFFFFF",
)

DARK = Theme(
    name="dark",
    bg="#0D1117",
    card_bg="#161B22",
    card_border="#30363D",
    title="#F0F6FC",
    subtitle="#8B949E",
    axis_label="#F0F6FC",
    axis_sub="#8B949E",
    grid="#21262D",
    rail="#30363D",
    tick="#8B949E",
    mmse_line="#2DD4BF",
    mmse_pill_bg="#134E4A",
    mmse_pill_fg="#5EEAD4",
    sg_line="#F59E0B",
    sg_pill_bg="#78350F",
    sg_pill_fg="#FDE68A",
    sub_callout="#8B949E",
    footer_bg="#161B22",
    footer_fg="#8B949E",
    footer_brand="#6E7681",
    dot_stroke="#161B22",
)


@dataclass(frozen=True)
class SeriesData:
    bn_seeds: tuple[float, ...]
    ln_seeds: tuple[float, ...]

    @property
    def bn_mean(self) -> float:
        return sum(self.bn_seeds) / len(self.bn_seeds)

    @property
    def ln_mean(self) -> float:
        return sum(self.ln_seeds) / len(self.ln_seeds)

    @property
    def delta(self) -> float:
        return self.ln_mean - self.bn_mean


def load_series() -> tuple[SeriesData, SeriesData]:
    """Read and validate the exact 2-seed ImageNette BN vs. LN rows from CSV."""
    expected_refs = {
        "mmse_bn": ("imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"),
        "mmse_ln": (
            "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42",
            "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43",
        ),
        "sg_bn": (
            "imagenette-400ep/shared-gauss-s42",
            "imagenette-400ep/shared-gauss-s43",
        ),
        "sg_ln": (
            "imagenette-ln-and-small-batch/ln-b256-shared-gauss-s42",
            "imagenette-ln-and-small-batch/ln-b256-shared-gauss-s43",
        ),
    }
    by_ref: dict[str, float] = {}
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ref = row["run_ref"]
            if any(ref in refs for refs in expected_refs.values()):
                by_ref[ref] = float(row["last4_lin_acc_pct"])

    missing = [ref for refs in expected_refs.values() for ref in refs if ref not in by_ref]
    if missing:
        raise ValueError(f"Missing expected rows in {CSV_PATH}: {missing}")

    mmse = SeriesData(
        bn_seeds=tuple(by_ref[r] for r in expected_refs["mmse_bn"]),
        ln_seeds=tuple(by_ref[r] for r in expected_refs["mmse_ln"]),
    )
    sg = SeriesData(
        bn_seeds=tuple(by_ref[r] for r in expected_refs["sg_bn"]),
        ln_seeds=tuple(by_ref[r] for r in expected_refs["sg_ln"]),
    )
    return mmse, sg


def _diamond(cx: float, cy: float, r: float, fill: str, stroke: str, stroke_w: float = 2.5) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"/>'


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg: str,
    fg: str,
    font_size: float = 16.5,
) -> str:
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.35
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" fill="{bg}"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-size="{font_size}" '
        f'font-weight="700" fill="{fg}">{escape(text)}</text>'
    )


def build_svg(theme: Theme, mmse: SeriesData, sg: SeriesData) -> str:
    w, h = 1280, 640

    # Plot coordinates
    x_bn = 345.0
    x_ln = 740.0
    y_top = 152.0   # 95%
    y_bot = 496.0   # 65%
    y_min_val = 65.0
    y_max_val = 95.0

    def y_of(val: float) -> float:
        return y_top + (y_max_val - val) / (y_max_val - y_min_val) * (y_bot - y_top)

    mmse_y_bn = y_of(mmse.bn_mean)
    mmse_y_ln = y_of(mmse.ln_mean)
    sg_y_bn = y_of(sg.bn_mean)
    sg_y_ln = y_of(sg.ln_mean)

    # Grid lines and left ticks
    grid_parts: list[str] = []
    for tick_val in (70, 75, 80, 85, 90, 95):
        gy = y_of(float(tick_val))
        dash = ' stroke-dasharray="5 5"' if tick_val != 70 else ' stroke-dasharray="5 5"'
        grid_parts.append(
            f'<line x1="120" y1="{gy:.1f}" x2="{x_ln + 34:.1f}" y2="{gy:.1f}" '
            f'stroke="{theme.grid}" stroke-width="1.2"{dash}/>'
        )
        if tick_val in (70, 80, 90):
            grid_parts.append(
                f'<text x="104" y="{gy + 5:.1f}" text-anchor="end" font-size="14" '
                f'font-weight="600" fill="{theme.tick}">{tick_val}%</text>'
            )

    # Vertical rails for BatchNorm and LayerNorm
    rails = [
        f'<line x1="{x_bn:.1f}" y1="{y_top - 10:.1f}" x2="{x_bn:.1f}" y2="{y_bot + 10:.1f}" '
        f'stroke="{theme.rail}" stroke-width="2"/>',
        f'<line x1="{x_ln:.1f}" y1="{y_top - 10:.1f}" x2="{x_ln:.1f}" y2="{y_bot + 10:.1f}" '
        f'stroke="{theme.rail}" stroke-width="2"/>',
    ]

    # Individual seed dots (clearly separated horizontally from mean markers)
    seed_parts: list[str] = []
    for idx, val in enumerate(sg.bn_seeds):
        dx = -16.0 if idx == 0 else 16.0
        seed_parts.append(
            f'<circle cx="{x_bn + dx:.1f}" cy="{y_of(val):.1f}" r="3.8" '
            f'fill="{theme.sg_line}" fill-opacity="0.55" stroke="{theme.dot_stroke}" stroke-width="1.2"/>'
        )
    for idx, val in enumerate(sg.ln_seeds):
        dx = -16.0 if idx == 0 else 16.0
        seed_parts.append(
            f'<circle cx="{x_ln + dx:.1f}" cy="{y_of(val):.1f}" r="3.8" '
            f'fill="{theme.sg_line}" fill-opacity="0.55" stroke="{theme.dot_stroke}" stroke-width="1.2"/>'
        )
    for idx, val in enumerate(mmse.bn_seeds):
        dx = -16.0 if idx == 0 else 16.0
        seed_parts.append(
            f'<circle cx="{x_bn + dx:.1f}" cy="{y_of(val):.1f}" r="3.8" '
            f'fill="{theme.mmse_line}" fill-opacity="0.55" stroke="{theme.dot_stroke}" stroke-width="1.2"/>'
        )
    for idx, val in enumerate(mmse.ln_seeds):
        dx = -16.0 if idx == 0 else 16.0
        seed_parts.append(
            f'<circle cx="{x_ln + dx:.1f}" cy="{y_of(val):.1f}" r="3.8" '
            f'fill="{theme.mmse_line}" fill-opacity="0.55" stroke="{theme.dot_stroke}" stroke-width="1.2"/>'
        )

    # Slopes (draw SG first, MMSE on top for crisp crossing)
    slopes = [
        f'<line x1="{x_bn:.1f}" y1="{sg_y_bn:.1f}" x2="{x_ln:.1f}" y2="{sg_y_ln:.1f}" '
        f'stroke="{theme.sg_line}" stroke-width="5.5" stroke-linecap="round"/>',
        f'<line x1="{x_bn:.1f}" y1="{mmse_y_bn:.1f}" x2="{x_ln:.1f}" y2="{mmse_y_ln:.1f}" '
        f'stroke="{theme.mmse_line}" stroke-width="5.5" stroke-linecap="round"/>',
    ]

    # Mean endpoint markers (circle for MMSE-LW, diamond for Shared Gaussianization)
    markers = [
        _diamond(x_bn, sg_y_bn, 9.5, theme.sg_line, theme.dot_stroke, 2.5),
        _diamond(x_ln, sg_y_ln, 9.5, theme.sg_line, theme.dot_stroke, 2.5),
        f'<circle cx="{x_bn:.1f}" cy="{mmse_y_bn:.1f}" r="8.5" fill="{theme.mmse_line}" '
        f'stroke="{theme.dot_stroke}" stroke-width="2.5"/>',
        f'<circle cx="{x_ln:.1f}" cy="{mmse_y_ln:.1f}" r="8.5" fill="{theme.mmse_line}" '
        f'stroke="{theme.dot_stroke}" stroke-width="2.5"/>',
    ]

    # Left endpoint labels (cleanly separated vertically)
    sg_left_y = sg_y_bn - 5.0
    mmse_left_y = mmse_y_bn + 14.0
    left_labels = [
        f'<text x="{x_bn - 30:.1f}" y="{sg_left_y:.1f}" text-anchor="end" font-size="22" '
        f'font-weight="700" fill="{theme.sg_line}">{sg.bn_mean:.1f}%</text>',
        f'<text x="{x_bn - 108:.1f}" y="{sg_left_y - 1:.1f}" text-anchor="end" font-size="16.5" '
        f'font-weight="600" fill="{theme.subtitle}">Shared Gauss.</text>',
        f'<text x="{x_bn - 30:.1f}" y="{mmse_left_y:.1f}" text-anchor="end" font-size="22" '
        f'font-weight="700" fill="{theme.mmse_line}">{mmse.bn_mean:.1f}%</text>',
        f'<text x="{x_bn - 108:.1f}" y="{mmse_left_y - 1:.1f}" text-anchor="end" font-size="16.5" '
        f'font-weight="600" fill="{theme.subtitle}">MMSE-LW</text>',
    ]

    # Right endpoint direct callouts
    rx = x_ln + 30.0
    mmse_delta_str = f"{mmse.delta:+.1f} pp".replace("-", "−")
    sg_delta_str = f"{sg.delta:+.1f} pp".replace("-", "−")
    right_labels = [
        # MMSE-LW right callout
        f'<text x="{rx:.1f}" y="{mmse_y_ln + 7:.1f}" font-size="24" font-weight="800" '
        f'fill="{theme.mmse_line}">{mmse.ln_mean:.1f}%</text>',
        f'<text x="{rx + 84:.1f}" y="{mmse_y_ln + 6:.1f}" font-size="21" font-weight="700" '
        f'fill="{theme.title}">MMSE-LW</text>',
        _pill(rx + 204, mmse_y_ln - 16, 98, 30, mmse_delta_str, theme.mmse_pill_bg, theme.mmse_pill_fg),
        f'<text x="{rx:.1f}" y="{mmse_y_ln + 33:.1f}" font-size="15.5" font-weight="500" '
        f'fill="{theme.sub_callout}">Nearly flat across projector norms</text>',
        # Shared Gaussianization right callout
        f'<text x="{rx:.1f}" y="{sg_y_ln + 7:.1f}" font-size="24" font-weight="800" '
        f'fill="{theme.sg_line}">{sg.ln_mean:.1f}%</text>',
        f'<text x="{rx + 84:.1f}" y="{sg_y_ln + 6:.1f}" font-size="21" font-weight="700" '
        f'fill="{theme.title}">Shared Gaussianization</text>',
        _pill(rx + 328, sg_y_ln - 16, 108, 30, sg_delta_str, theme.sg_pill_bg, theme.sg_pill_fg),
        f'<text x="{rx:.1f}" y="{sg_y_ln + 33:.1f}" font-size="15.5" font-weight="500" '
        f'fill="{theme.sub_callout}">Drops 20 pp when BatchNorm → LayerNorm</text>',
    ]

    # X-axis labels
    x_labels = [
        f'<text x="{x_bn:.1f}" y="{y_bot + 38:.1f}" text-anchor="middle" font-size="20" '
        f'font-weight="700" fill="{theme.axis_label}">BatchNorm</text>',
        f'<text x="{x_ln:.1f}" y="{y_bot + 38:.1f}" text-anchor="middle" font-size="20" '
        f'font-weight="700" fill="{theme.axis_label}">LayerNorm</text>',
        f'<text x="{(x_bn + x_ln) / 2:.1f}" y="{y_bot + 64:.1f}" text-anchor="middle" font-size="15" '
        f'font-weight="500" fill="{theme.axis_sub}">Projector hidden layers (only difference in recorded configs)</text>',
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

  <!-- Inner Card -->
  <rect x="24" y="20" width="{w - 48}" height="{h - 40}" rx="18" fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.5"/>

  <!-- Header -->
  <text x="64" y="76" font-size="34" font-weight="800" letter-spacing="-0.6" fill="{theme.title}">Does LayerNorm hurt? Depends on your SSL loss.</text>
  <text x="64" y="108" font-size="17" font-weight="500" fill="{theme.subtitle}">ImageNette · ViT-S/8 · 400 epochs · B = 256 · Frozen linear accuracy (last4, extended C grid)</text>

  <!-- Grid & Rails -->
  {chr(10).join("  " + s for s in grid_parts)}
  {chr(10).join("  " + s for s in rails)}

  <!-- Individual Seeds -->
  {chr(10).join("  " + s for s in seed_parts)}

  <!-- Main Slopes & Markers -->
  {chr(10).join("  " + s for s in slopes)}
  {chr(10).join("  " + s for s in markers)}

  <!-- Endpoint Labels -->
  {chr(10).join("  " + s for s in left_labels)}
  {chr(10).join("  " + s for s in right_labels)}

  <!-- X-axis Labels -->
  {chr(10).join("  " + s for s in x_labels)}

  <!-- Footer Strip -->
  <line x1="64" y1="582" x2="{w - 64}" y2="582" stroke="{theme.grid}" stroke-width="1.2"/>
  <text x="64" y="605" font-size="13.5" font-weight="500" fill="{theme.footer_fg}">2 seeds per point (small dots show individual seeds; markers show means) · Extended-grid CPU replay</text>
  <text x="{w - 64}" y="605" text-anchor="end" font-size="13.5" font-weight="600" fill="{theme.footer_brand}">langotime/stable-ssl-losses</text>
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
        "<style>html,body{margin:0;padding:0;width:1280px;height:640px;overflow:hidden;background:transparent;}"
        "img{display:block;width:1280px;height:640px;}</style></head>"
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
                "--window-size=1280,640",
                f"--screenshot={png_path.resolve()}",
                tmp_path.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    mmse, sg = load_series()
    for theme, svg_path, png_path in (
        (LIGHT, LIGHT_SVG, LIGHT_PNG),
        (DARK, DARK_SVG, DARK_PNG),
    ):
        svg_path.write_text(build_svg(theme, mmse, sg), encoding="utf-8")
        render_png(svg_path, png_path)
        print(f"Wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")
    print(
        f"Verified means — MMSE-LW: {mmse.bn_mean:.2f}% -> {mmse.ln_mean:.2f}% ({mmse.delta:+.2f} pp); "
        f"Shared Gauss.: {sg.bn_mean:.2f}% -> {sg.ln_mean:.2f}% ({sg.delta:+.2f} pp)"
    )


if __name__ == "__main__":
    main()

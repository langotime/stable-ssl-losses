#!/usr/bin/env python3
"""Generate light and dark README hero figures (1280x640 cross-domain dumbbell chart)
comparing SIGReg (LeJEPA) and MMSE-LW across Vision, Small Batch, 1D Time Series, and Text.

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
    row_alt: str
    title: str
    subtitle: str
    label_main: str
    label_sub: str
    grid: str
    tick: str
    mmse_color: str
    mmse_pill_bg: str
    mmse_pill_fg: str
    sigreg_color: str
    sigreg_pill_bg: str
    sigreg_pill_fg: str
    footer_fg: str
    footer_brand: str
    dot_stroke: str


LIGHT = Theme(
    name="light",
    bg="#F8FAFC",
    card_bg="#FFFFFF",
    card_border="#E2E8F0",
    row_alt="#F8FAFC",
    title="#0F172A",
    subtitle="#475569",
    label_main="#0F172A",
    label_sub="#64748B",
    grid="#E2E8F0",
    tick="#64748B",
    mmse_color="#0D9488",
    mmse_pill_bg="#CCFBF1",
    mmse_pill_fg="#0F766E",
    sigreg_color="#D97706",
    sigreg_pill_bg="#FEF3C7",
    sigreg_pill_fg="#B45309",
    footer_fg="#475569",
    footer_brand="#64748B",
    dot_stroke="#FFFFFF",
)

DARK = Theme(
    name="dark",
    bg="#0D1117",
    card_bg="#161B22",
    card_border="#30363D",
    row_alt="#1C2128",
    title="#F0F6FC",
    subtitle="#8B949E",
    label_main="#F0F6FC",
    label_sub="#8B949E",
    grid="#21262D",
    tick="#8B949E",
    mmse_color="#2DD4BF",
    mmse_pill_bg="#134E4A",
    mmse_pill_fg="#5EEAD4",
    sigreg_color="#F59E0B",
    sigreg_pill_bg="#78350F",
    sigreg_pill_fg="#FDE68A",
    footer_fg="#8B949E",
    footer_brand="#6E7681",
    dot_stroke="#161B22",
)


@dataclass(frozen=True)
class RegimeRow:
    title: str
    subtitle: str
    sigreg_seeds: tuple[float, ...]
    mmse_seeds: tuple[float, ...]

    @property
    def sigreg_mean(self) -> float:
        return sum(self.sigreg_seeds) / len(self.sigreg_seeds)

    @property
    def mmse_mean(self) -> float:
        return sum(self.mmse_seeds) / len(self.mmse_seeds)

    @property
    def mmse_minus_sigreg(self) -> float:
        return self.mmse_mean - self.sigreg_mean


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


def load_rows() -> tuple[RegimeRow, ...]:
    vision = _load_vision()
    text = _load_text()
    ts = _load_ts_ucr()

    def req(mapping: dict[str, float], keys: tuple[str, ...]) -> tuple[float, ...]:
        missing = [k for k in keys if k not in mapping]
        if missing:
            raise ValueError(f"Missing expected benchmark keys: {missing}")
        return tuple(mapping[k] for k in keys)

    return (
        RegimeRow(
            title="Vision · Balanced (BN, B = 256)",
            subtitle="ImageNette · ViT-S/8 · linear acc (2 seeds)",
            sigreg_seeds=req(
                vision,
                ("imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"),
            ),
            mmse_seeds=req(
                vision,
                ("imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"),
            ),
        ),
        RegimeRow(
            title="Vision · Small Batch (LN, B = 32)",
            subtitle="ImageNette · B·V − 1 < D · linear acc (s42)",
            sigreg_seeds=req(vision, ("imagenette-ln-and-small-batch/ln-b32-sigreg-l0p02-s42",)),
            mmse_seeds=req(vision, ("imagenette-ln-and-small-batch/ln-b32-mmse-lw-s42",)),
        ),
        RegimeRow(
            title="1D Time Series · Mixed UCR (LN)",
            subtitle="12 official UCR sets · ViT-XS · acc (2 seeds)",
            sigreg_seeds=req(ts, ("42-sigreg-mixed", "43-sigreg-mixed")),
            mmse_seeds=req(ts, ("42-mmse_lw-mixed", "43-mmse_lw-mixed")),
        ),
        RegimeRow(
            title="Text · Cross-Modal (BN, B = 128)*",
            subtitle="BERT-base → MantisV2 · R@10 (s42; LN: +35.4 pp)",
            sigreg_seeds=req(text, ("text-paramfree-sweep/warm-sigreg-hist-bn-b128-s42",)),
            mmse_seeds=req(text, ("text-paramfree-sweep/warm-mmse-lw-bn-b128-s42",)),
        ),
    )


def _diamond(cx: float, cy: float, r: float, fill: str, stroke: str, stroke_w: float = 2.4) -> str:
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
    font_size: float = 15.0,
) -> str:
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.35
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" fill="{bg}"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-size="{font_size}" '
        f'font-weight="700" fill="{fg}">{escape(text)}</text>'
    )


def build_svg(theme: Theme, rows: tuple[RegimeRow, ...]) -> str:
    w, h = 1280, 640

    # Horizontal score axis [55%, 95%]
    x_min = 435.0
    x_max = 1005.0
    v_min = 55.0
    v_max = 95.0

    def x_of(val: float) -> float:
        return x_min + (val - v_min) / (v_max - v_min) * (x_max - x_min)

    row_y0 = 190.0
    row_step = 94.0

    # Top legend (cleanly right-aligned to the chart edge)
    legend_y = 142.0
    legend = [
        _diamond(x_min + 10, legend_y - 5, 8.0, theme.sigreg_color, theme.dot_stroke, 2.0),
        f'<text x="{x_min + 26:.1f}" y="{legend_y:.1f}" font-size="16" font-weight="700" '
        f'fill="{theme.sigreg_color}">SIGReg</text>',
        f'<text x="{x_min + 89:.1f}" y="{legend_y:.1f}" font-size="15" font-weight="500" '
        f'fill="{theme.label_sub}">(LeJEPA, fixed λ)</text>',
        f'<circle cx="{x_min + 258:.1f}" cy="{legend_y - 5:.1f}" r="7.5" fill="{theme.mmse_color}" '
        f'stroke="{theme.dot_stroke}" stroke-width="2.0"/>',
        f'<text x="{x_min + 274:.1f}" y="{legend_y:.1f}" font-size="16" font-weight="700" '
        f'fill="{theme.mmse_color}">MMSE-LW</text>',
        f'<text x="{x_min + 358:.1f}" y="{legend_y:.1f}" font-size="15" font-weight="500" '
        f'fill="{theme.label_sub}">(zero-sweep default)</text>',
    ]

    # Grid lines & top/bottom axis labels
    y_grid_top = row_y0 - 30.0
    y_grid_bot = row_y0 + row_step * (len(rows) - 1) + 42.0
    grid_parts: list[str] = []
    for tick in (60, 70, 80, 90):
        gx = x_of(float(tick))
        grid_parts.append(
            f'<line x1="{gx:.1f}" y1="{y_grid_top:.1f}" x2="{gx:.1f}" y2="{y_grid_bot:.1f}" '
            f'stroke="{theme.grid}" stroke-width="1.3" stroke-dasharray="5 5"/>'
        )
        grid_parts.append(
            f'<text x="{gx:.1f}" y="{y_grid_bot + 22:.1f}" text-anchor="middle" font-size="14" '
            f'font-weight="600" fill="{theme.tick}">{tick}%</text>'
        )

    # Alternating row background bands (drawn behind grid lines)
    band_parts: list[str] = []
    for idx in range(len(rows)):
        cy = row_y0 + idx * row_step
        if idx % 2 == 1:
            band_parts.append(
                f'<rect x="52" y="{cy - 40:.1f}" width="{w - 104}" height="80" rx="12" fill="{theme.row_alt}"/>'
            )

    # Rows
    row_parts: list[str] = []
    pill_x = 1042.0
    pill_w = 178.0

    for idx, r in enumerate(rows):
        cy = row_y0 + idx * row_step

        # Left regime title & subtitle
        row_parts.append(
            f'<text x="68" y="{cy - 3:.1f}" font-size="18.5" font-weight="700" '
            f'fill="{theme.label_main}">{escape(r.title)}</text>'
        )
        row_parts.append(
            f'<text x="68" y="{cy + 20:.1f}" font-size="13.5" font-weight="500" '
            f'fill="{theme.label_sub}">{escape(r.subtitle)}</text>'
        )

        x_sig = x_of(r.sigreg_mean)
        x_mmse = x_of(r.mmse_mean)
        mmse_wins = r.mmse_mean >= r.sigreg_mean
        bar_col = theme.mmse_color if mmse_wins else theme.sigreg_color

        # Connecting dumbbell line
        row_parts.append(
            f'<line x1="{x_sig:.1f}" y1="{cy:.1f}" x2="{x_mmse:.1f}" y2="{cy:.1f}" '
            f'stroke="{bar_col}" stroke-width="5.5" stroke-linecap="round" stroke-opacity="0.88"/>'
        )

        # Individual seed dots (slightly offset vertically when 2 seeds exist)
        if len(r.sigreg_seeds) > 1:
            for s_idx, sval in enumerate(r.sigreg_seeds):
                dy = -14.0 if s_idx == 0 else 14.0
                row_parts.append(
                    f'<circle cx="{x_of(sval):.1f}" cy="{cy + dy:.1f}" r="3.4" '
                    f'fill="{theme.sigreg_color}" fill-opacity="0.55"/>'
                )
        if len(r.mmse_seeds) > 1:
            for s_idx, sval in enumerate(r.mmse_seeds):
                dy = -14.0 if s_idx == 0 else 14.0
                row_parts.append(
                    f'<circle cx="{x_of(sval):.1f}" cy="{cy + dy:.1f}" r="3.4" '
                    f'fill="{theme.mmse_color}" fill-opacity="0.55"/>'
                )

        # Endpoint markers
        row_parts.append(_diamond(x_sig, cy, 9.5, theme.sigreg_color, theme.dot_stroke, 2.4))
        row_parts.append(
            f'<circle cx="{x_mmse:.1f}" cy="{cy:.1f}" r="8.5" fill="{theme.mmse_color}" '
            f'stroke="{theme.dot_stroke}" stroke-width="2.4"/>'
        )

        # Direct value labels on the outer sides of the dumbbell
        if mmse_wins:
            sig_lx, sig_anchor = x_sig - 16.0, "end"
            mmse_lx, mmse_anchor = x_mmse + 15.0, "start"
        else:
            mmse_lx, mmse_anchor = x_mmse - 15.0, "end"
            sig_lx, sig_anchor = x_sig + 16.0, "start"

        row_parts.append(
            f'<text x="{sig_lx:.1f}" y="{cy + 6:.1f}" text-anchor="{sig_anchor}" font-size="16.5" '
            f'font-weight="700" fill="{theme.sigreg_color}">{r.sigreg_mean:.1f}%</text>'
        )
        row_parts.append(
            f'<text x="{mmse_lx:.1f}" y="{cy + 6:.1f}" text-anchor="{mmse_anchor}" font-size="16.5" '
            f'font-weight="700" fill="{theme.mmse_color}">{r.mmse_mean:.1f}%</text>'
        )

        # Right-column winner pill
        if mmse_wins:
            pill_txt = f"MMSE-LW +{r.mmse_minus_sigreg:.1f} pp"
            row_parts.append(
                _pill(pill_x, cy - 16, pill_w, 32, pill_txt, theme.mmse_pill_bg, theme.mmse_pill_fg)
            )
        else:
            pill_txt = f"SIGReg +{-r.mmse_minus_sigreg:.1f} pp"
            row_parts.append(
                _pill(pill_x, cy - 16, pill_w, 32, pill_txt, theme.sigreg_pill_bg, theme.sigreg_pill_fg)
            )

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
  <text x="64" y="74" font-size="33" font-weight="800" letter-spacing="-0.6" fill="{theme.title}">Same losses. Different regimes. Opposite winners.</text>
  <text x="64" y="106" font-size="16.5" font-weight="500" fill="{theme.subtitle}">SIGReg (LeJEPA) leads on balanced BN images, but loses to zero-sweep MMSE-LW on small batches, time series, and text</text>

  <!-- Legend -->
  {chr(10).join("  " + s for s in legend)}

  <!-- Alternating Row Bands -->
  {chr(10).join("  " + s for s in band_parts)}

  <!-- Grid -->
  {chr(10).join("  " + s for s in grid_parts)}

  <!-- Regime Dumbbell Rows -->
  {chr(10).join("  " + s for s in row_parts)}

  <!-- Footer Strip -->
  <line x1="64" y1="576" x2="{w - 64}" y2="576" stroke="{theme.grid}" stroke-width="1.2"/>
  <text x="64" y="600" font-size="13" font-weight="500" fill="{theme.footer_fg}">*Text uses half-range SIGReg (λ=0.5, matched opt; fixed-scale λ=0.02: 53.5%). Metrics vary by task (Acc / R@10); small dots = seeds.</text>
  <text x="{w - 64}" y="600" text-anchor="end" font-size="13" font-weight="600" fill="{theme.footer_brand}">langotime/stable-ssl-losses</text>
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
    rows = load_rows()
    for theme, svg_path, png_path in (
        (LIGHT, LIGHT_SVG, LIGHT_PNG),
        (DARK, DARK_SVG, DARK_PNG),
    ):
        svg_path.write_text(build_svg(theme, rows), encoding="utf-8")
        render_png(svg_path, png_path)
        print(f"Wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")
    for r in rows:
        print(
            f"  {r.title:38s} | SIGReg={r.sigreg_mean:5.2f}% | "
            f"MMSE-LW={r.mmse_mean:5.2f}% | delta={r.mmse_minus_sigreg:+6.2f} pp"
        )


if __name__ == "__main__":
    main()

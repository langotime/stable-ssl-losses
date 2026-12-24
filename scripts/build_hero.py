#!/usr/bin/env python3
"""Generate clean light and dark README hero figures (1280x640) contrasting:
  - SoTA Pretraining (Absolute):
      MMSE-LW 89% -> Tuned SIGReg 91% (~2 pp left on the table on balanced ImageNette)
  - Fast Research (Relative — before -> after arrows across three real changes):
      1. Change domain (Images -> Text, BN, λ=0.02):
           MMSE-LW 89% -> 99.6%  vs.  Fixed-λ SIGReg 91% -> 52%
      2. Change batch size (B=128 -> 32, scratch text, D=1024, LN):
           CC-PR (exact_b1) 96% -> 96%  vs.  CC-PR (1/D) 68% -> 53%
      3. Change data mix (Real -> Real + Synth, 1D UCR, 2 seeds):
           MMSE-LW 87% -> 91% (+3.7 pp)  vs.  Angular Log-MMD 87% -> 85% (-2.1 pp)

All plotted numbers are computed directly from archived benchmark files in benchmarks/.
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
TEXT_CSV = ROOT / "benchmarks" / "reference" / "task_vs_modality_text_runs.csv"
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
    frame_bg: str
    frame_border: str
    abs_bg: str
    abs_border: str
    rel_bg: str
    rel_border: str
    card_bg: str
    card_border: str
    track: str
    zero_line: str
    title: str
    subtitle: str
    label: str
    muted: str
    good: str
    good_soft: str
    abs_accent: str
    bad: str
    bad_soft: str
    abs_strip_bg: str
    abs_strip_fg: str
    rel_strip_bg: str
    rel_strip_fg: str
    dot_stroke: str


LIGHT = Theme(
    name="light",
    bg="#F8FAFC",
    frame_bg="#FFFFFF",
    frame_border="#E2E8F0",
    abs_bg="#F8FAFC",
    abs_border="#CBD5E1",
    rel_bg="#F0FDFA",
    rel_border="#5EEAD4",
    card_bg="#FFFFFF",
    card_border="#E2E8F0",
    track="#E2E8F0",
    zero_line="#94A3B8",
    title="#0F172A",
    subtitle="#475569",
    label="#0F172A",
    muted="#475569",
    good="#0D9488",
    good_soft="#CCFBF1",
    abs_accent="#D97706",
    bad="#DC2626",
    bad_soft="#FEE2E2",
    abs_strip_bg="#E2E8F0",
    abs_strip_fg="#1E293B",
    rel_strip_bg="#0F766E",
    rel_strip_fg="#FFFFFF",
    dot_stroke="#FFFFFF",
)

DARK = Theme(
    name="dark",
    bg="#0D1117",
    frame_bg="#161B22",
    frame_border="#30363D",
    abs_bg="#0D1117",
    abs_border="#30363D",
    rel_bg="#0B1F1E",
    rel_border="#115E59",
    card_bg="#161B22",
    card_border="#30363D",
    track="#21262D",
    zero_line="#6E7681",
    title="#F0F6FC",
    subtitle="#8B949E",
    label="#F0F6FC",
    muted="#9BA3AE",
    good="#2DD4BF",
    good_soft="#134E4A",
    abs_accent="#F59E0B",
    bad="#F87171",
    bad_soft="#450A0A",
    abs_strip_bg="#21262D",
    abs_strip_fg="#E6EDF3",
    rel_strip_bg="#115E59",
    rel_strip_fg="#F0FDFA",
    dot_stroke="#161B22",
)


@dataclass(frozen=True)
class HeroData:
    # Absolute: ImageNette BN (2 seeds, extended last4 grid)
    img_sigreg_bn: float
    img_mmse_bn: float
    # 1. Change domain: Images (ImageNette BN) -> Text (paraphrase R@1, BN, lambda=0.02)
    dom_mmse_after: float
    dom_sigreg_after: float
    # 2. Change batch size: Scratch text (D=1024, LN, paraphrase R@1, B=128 -> B=32)
    bs_exact_before: float
    bs_exact_after: float
    bs_invd_before: float
    bs_invd_after: float
    # 3. Change data mix: 1D Time Series UCR (L8, 2 seeds, Real -> Real + Synth)
    ts_mmse_before: float
    ts_mmse_after: float
    ts_ang_before: float
    ts_ang_after: float


def load_data() -> HeroData:
    with VISION_CSV.open(encoding="utf-8", newline="") as f:
        v_by_ref = {r["run_ref"]: float(r["last4_lin_acc_pct"]) for r in csv.DictReader(f)}

    def v_mean(refs: tuple[str, ...]) -> float:
        missing = [r for r in refs if r not in v_by_ref]
        if missing:
            raise ValueError(f"Missing vision rows: {missing}")
        return sum(v_by_ref[r] for r in refs) / len(refs)

    img_sigreg_bn = v_mean(("imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"))
    img_mmse_bn = v_mean(("imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"))

    with TEXT_CSV.open(encoding="utf-8", newline="") as f:
        t_by_ref = {r["reference"]: r for r in csv.DictReader(f)}

    def t_mean(refs: tuple[str, ...], col: str) -> float:
        missing = [r for r in refs if r not in t_by_ref]
        if missing:
            raise ValueError(f"Missing text rows: {missing}")
        return sum(float(t_by_ref[r][col]) for r in refs) / len(refs)

    dom_mmse_after = t_mean(("text-paramfree-sweep/warm-mmse-lw-bn-b128-s42",), "para_cw_cos_r1_pct")
    dom_sigreg_after = t_mean(
        (
            "text-warm-controls-and-sweeps/fixed-sigreg-l0p02-bn-b128-s42",
            "text-warm-controls-and-sweeps/fixed-sigreg-l0p02-bn-b128-s43",
        ),
        "para_cw_cos_r1_pct",
    )

    bs_exact_before = t_mean(
        ("text-ccpr-width-batch-scaling/ln-d1024-b128-exact-b1-s42",), "para_cw_cos_r1_pct"
    )
    bs_exact_after = t_mean(
        ("text-ccpr-width-batch-scaling/ln-d1024-b32-exact-b1-s42",), "para_cw_cos_r1_pct"
    )
    bs_invd_before = t_mean(
        ("text-ccpr-width-batch-scaling/ln-d1024-b128-inv-d-s42",), "para_cw_cos_r1_pct"
    )
    bs_invd_after = t_mean(
        ("text-ccpr-width-batch-scaling/ln-d1024-b32-inv-d-s42",), "para_cw_cos_r1_pct"
    )

    buckets: dict[str, list[float]] = {}
    with gzip.open(TS_READOUTS_GZ, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["feature"] == "L8" and row["task"].startswith("ucr_"):
                buckets.setdefault(row["run"], []).append(float(row["accuracy_fraction"]) * 100.0)

    def ts_ucr(run: str) -> float:
        vals = buckets.get(run, [])
        if len(vals) != 12:
            raise ValueError(f"Expected 12 UCR sets for {run}, got {len(vals)}")
        return sum(vals) / len(vals)

    def ts_pair(loss_key: str) -> tuple[float, float]:
        before = (ts_ucr(f"42-{loss_key}-real") + ts_ucr(f"43-{loss_key}-real")) / 2.0
        after = (ts_ucr(f"42-{loss_key}-mixed") + ts_ucr(f"43-{loss_key}-mixed")) / 2.0
        return before, after

    ts_mmse_before, ts_mmse_after = ts_pair("mmse_lw")
    ts_ang_before, ts_ang_after = ts_pair("angular_log_mmd")

    return HeroData(
        img_sigreg_bn=img_sigreg_bn,
        img_mmse_bn=img_mmse_bn,
        dom_mmse_after=dom_mmse_after,
        dom_sigreg_after=dom_sigreg_after,
        bs_exact_before=bs_exact_before,
        bs_exact_after=bs_exact_after,
        bs_invd_before=bs_invd_before,
        bs_invd_after=bs_invd_after,
        ts_mmse_before=ts_mmse_before,
        ts_mmse_after=ts_mmse_after,
        ts_ang_before=ts_ang_before,
        ts_ang_after=ts_ang_after,
    )


def _fmt_pct(v: float) -> str:
    return f"{v:.1f}%" if v >= 99.5 else f"{round(v)}%"


def _arrow_row(
    theme: Theme,
    y: float,
    label: str,
    before: float,
    after: float,
    bar_x: float,
    bar_w: float,
    text_right_x: float,
    v_min: float,
    v_max: float,
    color: str,
    marker_id: str,
    bold_label: bool,
    delta_suffix: str = "",
) -> str:
    def x_of(val: float) -> float:
        clamped = max(v_min, min(v_max, val))
        return bar_x + (clamped - v_min) / (v_max - v_min) * bar_w

    xb = x_of(before)
    xa = x_of(after)
    lbl_col = theme.label if bold_label else theme.muted
    lbl_wt = "700" if bold_label else "600"

    parts = [
        f'<text x="{bar_x - 14:.1f}" y="{y + 5:.1f}" text-anchor="end" font-size="15.5" '
        f'font-weight="{lbl_wt}" fill="{lbl_col}">{escape(label)}</text>',
        f'<line x1="{bar_x:.1f}" y1="{y:.1f}" x2="{bar_x + bar_w:.1f}" y2="{y:.1f}" '
        f'stroke="{theme.track}" stroke-width="6" stroke-linecap="round"/>',
    ]

    if abs(xa - xb) >= 8.0:
        # Pull line endpoint slightly back so arrowhead sits cleanly at xa
        sign = 1.0 if xa > xb else -1.0
        x_end = xa - sign * 5.0
        parts.append(
            f'<line x1="{xb:.1f}" y1="{y:.1f}" x2="{x_end:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="4.5" stroke-linecap="round" marker-end="url(#{marker_id})"/>'
        )
        # Start marker (hollow ring = before)
        parts.append(
            f'<circle cx="{xb:.1f}" cy="{y:.1f}" r="5.5" fill="{theme.card_bg}" '
            f'stroke="{color}" stroke-width="2.6"/>'
        )
    else:
        # Flat / unchanged — solid double-ring dot showing stability
        parts.append(
            f'<circle cx="{xa:.1f}" cy="{y:.1f}" r="7.5" fill="{color}" '
            f'stroke="{theme.dot_stroke}" stroke-width="2.2"/>'
        )

    val_str = f"{_fmt_pct(before)} → {_fmt_pct(after)}"
    if delta_suffix:
        val_str = f"{val_str}  ({delta_suffix})"
    parts.append(
        f'<text x="{text_right_x:.1f}" y="{y + 5.5:.1f}" text-anchor="end" font-size="16" '
        f'font-weight="800" fill="{color}">{escape(val_str)}</text>'
    )
    return "\n  ".join(parts)


def _change_card(
    theme: Theme,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    good_row: tuple[str, float, float, str],
    bad_row: tuple[str, float, float, str],
    v_min: float,
    v_max: float,
) -> str:
    pad = 22.0
    label_w = 160.0
    val_w = 204.0
    bar_x = x + pad + label_w
    bar_w = w - 2 * pad - label_w - val_w
    right_x = x + w - pad

    y1 = y + 54.0
    y2 = y + 84.0

    r1 = _arrow_row(
        theme,
        y1,
        good_row[0],
        good_row[1],
        good_row[2],
        bar_x,
        bar_w,
        right_x,
        v_min,
        v_max,
        theme.good,
        "arr-good",
        bold_label=True,
        delta_suffix=good_row[3],
    )
    r2 = _arrow_row(
        theme,
        y2,
        bad_row[0],
        bad_row[1],
        bad_row[2],
        bar_x,
        bar_w,
        right_x,
        v_min,
        v_max,
        theme.bad,
        "arr-bad",
        bold_label=False,
        delta_suffix=bad_row[3],
    )

    return "\n  ".join(
        [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
            f'fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.2"/>',
            f'<text x="{x + pad:.1f}" y="{y + 27:.1f}" font-size="18" font-weight="800" '
            f'letter-spacing="-0.2" fill="{theme.label}">{escape(title)}</text>',
            f'<text x="{right_x:.1f}" y="{y + 26:.1f}" text-anchor="end" font-size="14" '
            f'font-weight="500" fill="{theme.muted}">{escape(subtitle)}</text>',
            r1,
            r2,
        ]
    )


def build_svg(theme: Theme, d: HeroData) -> str:
    w, h = 1280, 640

    abs_x, abs_y, abs_w, abs_h = 48.0, 96.0, 356.0, 504.0
    rel_x, rel_y, rel_w, rel_h = 424.0, 96.0, 808.0, 504.0

    abs_bar_x = abs_x + 26.0
    abs_bar_w = abs_w - 52.0
    sig_w = abs_bar_w * (d.img_sigreg_bn / 100.0)
    mmse_w = abs_bar_w * (d.img_mmse_bn / 100.0)
    gap_pp = d.img_sigreg_bn - d.img_mmse_bn

    # Three wide stacked Change cards inside RELATIVE
    card_x = rel_x + 20.0
    card_w = rel_w - 40.0
    card_h = 104.0
    card_gap = 12.0
    cy0 = rel_y + 94.0

    c1 = _change_card(
        theme,
        card_x,
        cy0,
        card_w,
        card_h,
        title="1. Change domain",
        subtitle="Images → Text · BN · λ kept at 0.02",
        good_row=("MMSE-LW", d.img_mmse_bn, d.dom_mmse_after, "stable"),
        bad_row=("Fixed-λ SIGReg", d.img_sigreg_bn, d.dom_sigreg_after, "needs λ"),
        v_min=45.0,
        v_max=100.0,
    )
    c2 = _change_card(
        theme,
        card_x,
        cy0 + (card_h + card_gap),
        card_w,
        card_h,
        title="2. Change batch size",
        subtitle="B = 128 → 32 · scratch text (D = 1024)",
        good_row=("CC-PR (exact_b1)", d.bs_exact_before, d.bs_exact_after, "flat"),
        bad_row=("CC-PR (naive 1/D)", d.bs_invd_before, d.bs_invd_after, "−16 pp"),
        v_min=45.0,
        v_max=100.0,
    )
    c3 = _change_card(
        theme,
        card_x,
        cy0 + 2 * (card_h + card_gap),
        card_w,
        card_h,
        title="3. Change data mix",
        subtitle="Real → Real + Synth · 1D UCR (2 seeds)",
        good_row=(
            "MMSE-LW",
            d.ts_mmse_before,
            d.ts_mmse_after,
            f"+{d.ts_mmse_after - d.ts_mmse_before:.1f} pp",
        ),
        bad_row=(
            "Angular Log-MMD",
            d.ts_ang_before,
            d.ts_ang_after,
            f"{d.ts_ang_after - d.ts_ang_before:+.1f} pp".replace("-", "−"),
        ),
        v_min=82.0,
        v_max=93.0,
    )

    strip_y = abs_y + abs_h - 66.0
    strip_h = 46.0

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <style>
      text {{
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Segoe UI", Helvetica, Arial, sans-serif;
      }}
    </style>
    <marker id="arr-good" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{theme.good}"/>
    </marker>
    <marker id="arr-bad" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="{theme.bad}"/>
    </marker>
  </defs>

  <!-- Outer Canvas -->
  <rect width="{w}" height="{h}" fill="{theme.bg}"/>

  <!-- Inner Frame -->
  <rect x="20" y="18" width="{w - 40}" height="{h - 36}" rx="20" fill="{theme.frame_bg}" stroke="{theme.frame_border}" stroke-width="1.5"/>

  <!-- Main Title -->
  <text x="48" y="68" font-size="33" font-weight="800" letter-spacing="-0.6" fill="{theme.title}">Chasing peak score, or testing an idea?</text>

  <!-- LEFT PANEL: SoTA Pretraining (Absolute) -->
  <rect x="{abs_x:.1f}" y="{abs_y:.1f}" width="{abs_w:.1f}" height="{abs_h:.1f}" rx="16" fill="{theme.abs_bg}" stroke="{theme.abs_border}" stroke-width="1.6"/>
  <text x="{abs_x + 26:.1f}" y="{abs_y + 42:.1f}" font-size="25" font-weight="900" letter-spacing="0.3" fill="{theme.abs_accent}">ABSOLUTE</text>
  <text x="{abs_x + 26:.1f}" y="{abs_y + 70:.1f}" font-size="17" font-weight="600" fill="{theme.muted}">SoTA pretraining</text>

  <!-- Giant ~2 pp callout -->
  <text x="{abs_x + abs_w / 2:.1f}" y="{abs_y + 184:.1f}" text-anchor="middle" font-size="76" font-weight="900" letter-spacing="-2.0" fill="{theme.title}">~{round(gap_pp)} pp</text>
  <text x="{abs_x + abs_w / 2:.1f}" y="{abs_y + 216:.1f}" text-anchor="middle" font-size="18" font-weight="600" fill="{theme.muted}">left on the table</text>

  <!-- Balanced ImageNette BN comparison -->
  <text x="{abs_bar_x:.1f}" y="{abs_y + 270:.1f}" font-size="14.5" font-weight="600" fill="{theme.muted}">Balanced ImageNette (BN · 2 seeds)</text>

  <text x="{abs_bar_x:.1f}" y="{abs_y + 302:.1f}" font-size="15.5" font-weight="700" fill="{theme.label}">Tuned SIGReg (λ = 0.02)</text>
  <text x="{abs_bar_x + abs_bar_w:.1f}" y="{abs_y + 302:.1f}" text-anchor="end" font-size="17" font-weight="800" fill="{theme.abs_accent}">{round(d.img_sigreg_bn)}%</text>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 312:.1f}" width="{abs_bar_w:.1f}" height="16" rx="5" fill="{theme.track}"/>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 312:.1f}" width="{sig_w:.1f}" height="16" rx="5" fill="{theme.abs_accent}"/>

  <text x="{abs_bar_x:.1f}" y="{abs_y + 360:.1f}" font-size="15.5" font-weight="700" fill="{theme.label}">MMSE-LW (no λ)</text>
  <text x="{abs_bar_x + abs_bar_w:.1f}" y="{abs_y + 360:.1f}" text-anchor="end" font-size="17" font-weight="800" fill="{theme.good}">{round(d.img_mmse_bn)}%</text>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 370:.1f}" width="{abs_bar_w:.1f}" height="16" rx="5" fill="{theme.track}"/>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 370:.1f}" width="{mmse_w:.1f}" height="16" rx="5" fill="{theme.good}"/>

  <!-- Left Action Strip -->
  <rect x="{abs_x + 20:.1f}" y="{strip_y:.1f}" width="{abs_w - 40:.1f}" height="{strip_h:.1f}" rx="10" fill="{theme.abs_strip_bg}"/>
  <text x="{abs_x + abs_w / 2:.1f}" y="{strip_y + 29:.1f}" text-anchor="middle" font-size="15.5" font-weight="700" fill="{theme.abs_strip_fg}">Worth tuning λ once the design is set</text>

  <!-- RIGHT PANEL: Research (Relative) -->
  <rect x="{rel_x:.1f}" y="{rel_y:.1f}" width="{rel_w:.1f}" height="{rel_h:.1f}" rx="16" fill="{theme.rel_bg}" stroke="{theme.rel_border}" stroke-width="2.0"/>
  <text x="{rel_x + 22:.1f}" y="{rel_y + 42:.1f}" font-size="25" font-weight="900" letter-spacing="0.3" fill="{theme.good}">RELATIVE</text>
  <text x="{rel_x + 22:.1f}" y="{rel_y + 70:.1f}" font-size="17" font-weight="600" fill="{theme.muted}">Fast research — what happens when you change one axis without tuning</text>

  <!-- Three Stacked Before -> After Change Cards -->
  {c1}
  {c2}
  {c3}

  <!-- Right Action Strip -->
  <rect x="{rel_x + 20:.1f}" y="{strip_y:.1f}" width="{rel_w - 40:.1f}" height="{strip_h:.1f}" rx="10" fill="{theme.rel_strip_bg}"/>
  <text x="{rel_x + rel_w / 2:.1f}" y="{strip_y + 29:.1f}" text-anchor="middle" font-size="16" font-weight="700" fill="{theme.rel_strip_fg}">Start with a zero-sweep loss + paired head — then check if conclusions hold</text>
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
    d = load_data()
    for theme, svg_path, png_path in (
        (LIGHT, LIGHT_SVG, LIGHT_PNG),
        (DARK, DARK_SVG, DARK_PNG),
    ):
        svg_path.write_text(build_svg(theme, d), encoding="utf-8")
        render_png(svg_path, png_path)
        print(f"Wrote {svg_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")
    print(
        f"  ABSOLUTE (ImageNette BN): MMSE-LW {d.img_mmse_bn:.1f}% -> SIGReg {d.img_sigreg_bn:.1f}%\n"
        f"  1. Change domain:         MMSE-LW {d.img_mmse_bn:.1f}% -> {d.dom_mmse_after:.1f}% | "
        f"SIGReg {d.img_sigreg_bn:.1f}% -> {d.dom_sigreg_after:.1f}%\n"
        f"  2. Change batch size:     CC-PR exact_b1 {d.bs_exact_before:.1f}% -> {d.bs_exact_after:.1f}% | "
        f"CC-PR 1/D {d.bs_invd_before:.1f}% -> {d.bs_invd_after:.1f}%\n"
        f"  3. Change data mix:       MMSE-LW {d.ts_mmse_before:.1f}% -> {d.ts_mmse_after:.1f}% ({d.ts_mmse_after - d.ts_mmse_before:+.1f} pp) | "
        f"Angular Log-MMD {d.ts_ang_before:.1f}% -> {d.ts_ang_after:.1f}% ({d.ts_ang_after - d.ts_ang_before:+.1f} pp)"
    )


if __name__ == "__main__":
    main()

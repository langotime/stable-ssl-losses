#!/usr/bin/env python3
"""Generate clean light and dark README hero figures (1280x640) contrasting:
  - ABSOLUTE (SoTA pretraining): ~2 pp left on the table on balanced ImageNette (SIGReg 91% vs MMSE-LW 89%)
  - RELATIVE (fast research iteration): four stress tests where untuned or mismatched losses drop 18-68 pp or flip signs:
      1. New domain (Text, BN, same lambda=0.02): MMSE-LW 99.6% vs Fixed-scale SIGReg 52.4% (retuned lambda=0.25: 94%)
      2. Small batch (B=32, scratch text, LN heads, 1 seed): MMSE-LW 96.3% vs Half-range SIGReg 27.6%
      3. Data hypothesis (1D time series UCR, 2 seeds): MMSE-LW +3.7 pp vs Angular Log-MMD -2.1 pp
      4. Head swap (ImageNette BN -> LN, 2 seeds): MMSE-LW -1.6 pp vs Shared Gaussianization -20.1 pp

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
    abs_accent: str
    bad: str
    abs_strip_bg: str
    abs_strip_fg: str
    rel_strip_bg: str
    rel_strip_fg: str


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
    abs_accent="#D97706",
    bad="#DC2626",
    abs_strip_bg="#E2E8F0",
    abs_strip_fg="#1E293B",
    rel_strip_bg="#0F766E",
    rel_strip_fg="#FFFFFF",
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
    abs_accent="#F59E0B",
    bad="#F87171",
    abs_strip_bg="#21262D",
    abs_strip_fg="#E6EDF3",
    rel_strip_bg="#115E59",
    rel_strip_fg="#F0FDFA",
)


@dataclass(frozen=True)
class HeroData:
    # Absolute: ImageNette BN 2 seeds (extended last4 grid)
    img_sigreg_bn: float
    img_mmse_bn: float
    # Relative 1: New domain (Text BN, lambda=0.02, paraphrase R@1)
    domain_mmse: float
    domain_sigreg: float
    # Relative 2: Small batch B=32 (Scratch text, LN heads, 1 seed, 5-attr exact)
    small_b_mmse: float
    small_b_sigreg: float
    # Relative 3: Data hypothesis (1D Time Series UCR mixed - real, 2 seeds, L8)
    ts_mmse_delta: float
    ts_ang_delta: float
    # Relative 4: Swap head BN -> LN (ImageNette 2 seeds, extended last4 grid)
    swap_mmse_delta: float
    swap_sg_delta: float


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
    img_mmse_ln = v_mean(
        ("imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42", "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43")
    )
    img_sg_bn = v_mean(("imagenette-400ep/shared-gauss-s42", "imagenette-400ep/shared-gauss-s43"))
    img_sg_ln = v_mean(
        (
            "imagenette-ln-and-small-batch/ln-b256-shared-gauss-s42",
            "imagenette-ln-and-small-batch/ln-b256-shared-gauss-s43",
        )
    )

    with TEXT_CSV.open(encoding="utf-8", newline="") as f:
        t_by_ref = {r["reference"]: r for r in csv.DictReader(f)}

    def t_mean(refs: tuple[str, ...], col: str) -> float:
        missing = [r for r in refs if r not in t_by_ref]
        if missing:
            raise ValueError(f"Missing text rows: {missing}")
        return sum(float(t_by_ref[r][col]) for r in refs) / len(refs)

    domain_mmse = t_mean(("text-paramfree-sweep/warm-mmse-lw-bn-b128-s42",), "para_cw_cos_r1_pct")
    domain_sigreg = t_mean(
        (
            "text-warm-controls-and-sweeps/fixed-sigreg-l0p02-bn-b128-s42",
            "text-warm-controls-and-sweeps/fixed-sigreg-l0p02-bn-b128-s43",
        ),
        "para_cw_cos_r1_pct",
    )
    small_b_mmse = t_mean(
        ("text-scratch-b32-singularity/scratch-b32-mmse-lw-ln-s42",),
        "clf_tech_l12_zstd_exact5_all_pct",
    )
    small_b_sigreg = t_mean(
        ("text-scratch-b32-singularity/scratch-b32-sigreg-hist-ln-s42",),
        "clf_tech_l12_zstd_exact5_all_pct",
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

    def mix_delta(loss_key: str) -> float:
        return (
            (ts_ucr(f"42-{loss_key}-mixed") - ts_ucr(f"42-{loss_key}-real"))
            + (ts_ucr(f"43-{loss_key}-mixed") - ts_ucr(f"43-{loss_key}-real"))
        ) / 2.0

    return HeroData(
        img_sigreg_bn=img_sigreg_bn,
        img_mmse_bn=img_mmse_bn,
        domain_mmse=domain_mmse,
        domain_sigreg=domain_sigreg,
        small_b_mmse=small_b_mmse,
        small_b_sigreg=small_b_sigreg,
        ts_mmse_delta=mix_delta("mmse_lw"),
        ts_ang_delta=mix_delta("angular_log_mmd"),
        swap_mmse_delta=img_mmse_ln - img_mmse_bn,
        swap_sg_delta=img_sg_ln - img_sg_bn,
    )


def _mini_pct_card(
    theme: Theme,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    good_name: str,
    good_val: float,
    bad_name: str,
    bad_val: float,
) -> str:
    pad = 18.0
    label_w = 132.0
    val_w = 68.0
    bar_x = x + pad + label_w
    bar_w = w - 2 * pad - label_w - val_w
    bar_h = 18.0

    gw = max(8.0, bar_w * (good_val / 100.0))
    bw = max(8.0, bar_w * (bad_val / 100.0))
    y1 = y + 74.0
    y2 = y + 110.0

    good_str = f"{good_val:.1f}%" if good_val >= 99.5 else f"{round(good_val)}%"
    bad_str = f"{round(bad_val)}%"
    return "\n  ".join(
        [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
            f'fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.2"/>',
            f'<text x="{x + pad:.1f}" y="{y + 28:.1f}" font-size="18.5" font-weight="800" '
            f'letter-spacing="-0.2" fill="{theme.label}">{escape(title)}</text>',
            f'<text x="{x + pad:.1f}" y="{y + 50:.1f}" font-size="14" font-weight="500" '
            f'fill="{theme.muted}">{escape(subtitle)}</text>',
            # Good row
            f'<text x="{bar_x - 10:.1f}" y="{y1 + 14:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="700" fill="{theme.label}">{escape(good_name)}</text>',
            f'<rect x="{bar_x:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y1:.1f}" width="{gw:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.good}"/>',
            f'<text x="{x + w - pad:.1f}" y="{y1 + 15:.1f}" text-anchor="end" font-size="17" '
            f'font-weight="800" fill="{theme.good}">{good_str}</text>',
            # Bad row
            f'<text x="{bar_x - 10:.1f}" y="{y2 + 14:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="600" fill="{theme.muted}">{escape(bad_name)}</text>',
            f'<rect x="{bar_x:.1f}" y="{y2:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.bad}"/>',
            f'<text x="{x + w - pad:.1f}" y="{y2 + 15:.1f}" text-anchor="end" font-size="17" '
            f'font-weight="800" fill="{theme.bad}">{bad_str}</text>',
        ]
    )


def _mini_sign_card(
    theme: Theme,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    good_name: str,
    good_delta: float,
    bad_name: str,
    bad_delta: float,
) -> str:
    pad = 18.0
    label_w = 132.0
    val_w = 78.0
    bar_x = x + pad + label_w
    bar_w = w - 2 * pad - label_w - val_w
    bar_h = 18.0

    # Zero axis at 40% so both -2.1 and +3.7 have bold visual length
    zero_x = bar_x + bar_w * 0.40
    scale = (bar_w * 0.60) / 4.5
    gw = max(10.0, good_delta * scale)
    bw = max(10.0, abs(bad_delta) * scale)
    y1 = y + 74.0
    y2 = y + 110.0

    good_txt = f"+{good_delta:.1f} pp"
    bad_txt = f"{bad_delta:+.1f} pp".replace("-", "−")

    return "\n  ".join(
        [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
            f'fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.2"/>',
            f'<text x="{x + pad:.1f}" y="{y + 28:.1f}" font-size="18.5" font-weight="800" '
            f'letter-spacing="-0.2" fill="{theme.label}">{escape(title)}</text>',
            f'<text x="{x + pad:.1f}" y="{y + 50:.1f}" font-size="14" font-weight="500" '
            f'fill="{theme.muted}">{escape(subtitle)}</text>',
            # Tracks
            f'<rect x="{bar_x:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y2:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.track}"/>',
            # Diverging bars
            f'<rect x="{zero_x:.1f}" y="{y1:.1f}" width="{gw:.1f}" height="{bar_h:.1f}" rx="4" fill="{theme.good}"/>',
            f'<rect x="{zero_x - bw:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="4" fill="{theme.bad}"/>',
            # Zero axis
            f'<line x1="{zero_x:.1f}" y1="{y1 - 6:.1f}" x2="{zero_x:.1f}" y2="{y2 + bar_h + 6:.1f}" '
            f'stroke="{theme.zero_line}" stroke-width="2"/>',
            # Names
            f'<text x="{bar_x - 10:.1f}" y="{y1 + 14:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="700" fill="{theme.label}">{escape(good_name)}</text>',
            f'<text x="{bar_x - 10:.1f}" y="{y2 + 14:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="600" fill="{theme.muted}">{escape(bad_name)}</text>',
            # Values
            f'<text x="{x + w - pad:.1f}" y="{y1 + 14.5:.1f}" text-anchor="end" font-size="16" '
            f'font-weight="800" fill="{theme.good}">{escape(good_txt)}</text>',
            f'<text x="{x + w - pad:.1f}" y="{y2 + 14.5:.1f}" text-anchor="end" font-size="16" '
            f'font-weight="800" fill="{theme.bad}">{escape(bad_txt)}</text>',
        ]
    )


def _mini_drop_card(
    theme: Theme,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    good_name: str,
    good_drop: float,
    bad_name: str,
    bad_drop: float,
) -> str:
    pad = 18.0
    label_w = 132.0
    val_w = 78.0
    bar_x = x + pad + label_w
    bar_w = w - 2 * pad - label_w - val_w
    bar_h = 18.0

    # Magnitude of drop out of 25 pp (smaller bar = more robust!)
    max_drop = 24.0
    gw = max(7.0, bar_w * (abs(good_drop) / max_drop))
    bw = max(7.0, bar_w * (abs(bad_drop) / max_drop))
    y1 = y + 74.0
    y2 = y + 110.0

    good_txt = f"{good_drop:+.1f} pp".replace("-", "−")
    bad_txt = f"{bad_drop:+.1f} pp".replace("-", "−")

    return "\n  ".join(
        [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" '
            f'fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.2"/>',
            f'<text x="{x + pad:.1f}" y="{y + 28:.1f}" font-size="18.5" font-weight="800" '
            f'letter-spacing="-0.2" fill="{theme.label}">{escape(title)}</text>',
            f'<text x="{x + pad:.1f}" y="{y + 50:.1f}" font-size="14" font-weight="500" '
            f'fill="{theme.muted}">{escape(subtitle)}</text>',
            # Good row (tiny drop)
            f'<text x="{bar_x - 10:.1f}" y="{y1 + 14:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="700" fill="{theme.label}">{escape(good_name)}</text>',
            f'<rect x="{bar_x:.1f}" y="{y1:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y1:.1f}" width="{gw:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.good}"/>',
            f'<text x="{x + w - pad:.1f}" y="{y1 + 14.5:.1f}" text-anchor="end" font-size="16" '
            f'font-weight="800" fill="{theme.good}">{escape(good_txt)}</text>',
            # Bad row (huge drop)
            f'<text x="{bar_x - 10:.1f}" y="{y2 + 14:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="600" fill="{theme.muted}">{escape(bad_name)}</text>',
            f'<rect x="{bar_x:.1f}" y="{y2:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="5" fill="{theme.bad}"/>',
            f'<text x="{x + w - pad:.1f}" y="{y2 + 14.5:.1f}" text-anchor="end" font-size="16" '
            f'font-weight="800" fill="{theme.bad}">{escape(bad_txt)}</text>',
        ]
    )


def build_svg(theme: Theme, d: HeroData) -> str:
    w, h = 1280, 640

    # Left panel: ABSOLUTE
    abs_x, abs_y, abs_w, abs_h = 48.0, 98.0, 356.0, 502.0
    # Right panel: RELATIVE
    rel_x, rel_y, rel_w, rel_h = 424.0, 98.0, 808.0, 502.0

    # Left mini-bars for ImageNette BN (91.0% vs 88.9%)
    abs_bar_x = abs_x + 26.0
    abs_bar_w = abs_w - 52.0
    sig_w = abs_bar_w * (d.img_sigreg_bn / 100.0)
    mmse_w = abs_bar_w * (d.img_mmse_bn / 100.0)
    gap_pp = d.img_sigreg_bn - d.img_mmse_bn

    # Right 2x2 cards inside RELATIVE panel
    card_gap = 16.0
    card_w = (rel_w - 40.0 - card_gap) / 2.0
    card_h = 148.0
    cx0 = rel_x + 20.0
    cy0 = rel_y + 98.0

    c1 = _mini_pct_card(
        theme,
        cx0,
        cy0,
        card_w,
        card_h,
        title="New domain (Text)",
        subtitle="λ kept at 0.02 · BN (retuned: 94%)",
        good_name="MMSE-LW",
        good_val=d.domain_mmse,
        bad_name="Fixed SIGReg",
        bad_val=d.domain_sigreg,
    )
    c2 = _mini_pct_card(
        theme,
        cx0 + card_w + card_gap,
        cy0,
        card_w,
        card_h,
        title="Small batch (B = 32)",
        subtitle="Scratch text · LN heads · 1 seed",
        good_name="MMSE-LW",
        good_val=d.small_b_mmse,
        bad_name="Half SIGReg",
        bad_val=d.small_b_sigreg,
    )
    c3 = _mini_sign_card(
        theme,
        cx0,
        cy0 + card_h + card_gap,
        card_w,
        card_h,
        title="Mix synthetic + real?",
        subtitle="1D time series UCR · 2 seeds",
        good_name="MMSE-LW",
        good_delta=d.ts_mmse_delta,
        bad_name="Angular MMD",
        bad_delta=d.ts_ang_delta,
    )
    c4 = _mini_drop_card(
        theme,
        cx0 + card_w + card_gap,
        cy0 + card_h + card_gap,
        card_w,
        card_h,
        title="Swap head (BN → LN)",
        subtitle="ImageNette drop · 2 seeds",
        good_name="MMSE-LW",
        good_drop=d.swap_mmse_delta,
        bad_name="Shared Gauss.",
        bad_drop=d.swap_sg_delta,
    )

    strip_y = abs_y + abs_h - 68.0
    strip_h = 48.0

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
  <rect x="20" y="18" width="{w - 40}" height="{h - 36}" rx="20" fill="{theme.frame_bg}" stroke="{theme.frame_border}" stroke-width="1.5"/>

  <!-- Main Title -->
  <text x="48" y="68" font-size="33" font-weight="800" letter-spacing="-0.6" fill="{theme.title}">Chasing peak score, or testing an idea?</text>

  <!-- LEFT PANEL: ABSOLUTE (SoTA pretraining) -->
  <rect x="{abs_x:.1f}" y="{abs_y:.1f}" width="{abs_w:.1f}" height="{abs_h:.1f}" rx="16" fill="{theme.abs_bg}" stroke="{theme.abs_border}" stroke-width="1.6"/>
  <text x="{abs_x + 26:.1f}" y="{abs_y + 44:.1f}" font-size="26" font-weight="900" letter-spacing="0.4" fill="{theme.abs_accent}">ABSOLUTE</text>
  <text x="{abs_x + 26:.1f}" y="{abs_y + 72:.1f}" font-size="17" font-weight="600" fill="{theme.muted}">SoTA pretraining</text>

  <!-- Giant 2 pp callout -->
  <text x="{abs_x + abs_w / 2:.1f}" y="{abs_y + 186:.1f}" text-anchor="middle" font-size="76" font-weight="900" letter-spacing="-2.0" fill="{theme.title}">~{round(gap_pp)} pp</text>
  <text x="{abs_x + abs_w / 2:.1f}" y="{abs_y + 218:.1f}" text-anchor="middle" font-size="18" font-weight="600" fill="{theme.muted}">left on the table</text>

  <!-- Balanced ImageNette BN comparison -->
  <text x="{abs_bar_x:.1f}" y="{abs_y + 272:.1f}" font-size="14.5" font-weight="600" fill="{theme.muted}">Balanced ImageNette (BN · 2 seeds)</text>

  <text x="{abs_bar_x:.1f}" y="{abs_y + 304:.1f}" font-size="15.5" font-weight="700" fill="{theme.label}">SIGReg (λ = 0.02)</text>
  <text x="{abs_bar_x + abs_bar_w:.1f}" y="{abs_y + 304:.1f}" text-anchor="end" font-size="17" font-weight="800" fill="{theme.abs_accent}">{d.img_sigreg_bn:.1f}%</text>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 314:.1f}" width="{abs_bar_w:.1f}" height="16" rx="5" fill="{theme.track}"/>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 314:.1f}" width="{sig_w:.1f}" height="16" rx="5" fill="{theme.abs_accent}"/>

  <text x="{abs_bar_x:.1f}" y="{abs_y + 362:.1f}" font-size="15.5" font-weight="700" fill="{theme.label}">MMSE-LW (no λ)</text>
  <text x="{abs_bar_x + abs_bar_w:.1f}" y="{abs_y + 362:.1f}" text-anchor="end" font-size="17" font-weight="800" fill="{theme.good}">{d.img_mmse_bn:.1f}%</text>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 372:.1f}" width="{abs_bar_w:.1f}" height="16" rx="5" fill="{theme.track}"/>
  <rect x="{abs_bar_x:.1f}" y="{abs_y + 372:.1f}" width="{mmse_w:.1f}" height="16" rx="5" fill="{theme.good}"/>

  <!-- Left Action Strip -->
  <rect x="{abs_x + 20:.1f}" y="{strip_y:.1f}" width="{abs_w - 40:.1f}" height="{strip_h:.1f}" rx="10" fill="{theme.abs_strip_bg}"/>
  <text x="{abs_x + abs_w / 2:.1f}" y="{strip_y + 30:.1f}" text-anchor="middle" font-size="15.5" font-weight="700" fill="{theme.abs_strip_fg}">Worth tuning λ once the design is set</text>

  <!-- RIGHT PANEL: RELATIVE (Fast research iteration) -->
  <rect x="{rel_x:.1f}" y="{rel_y:.1f}" width="{rel_w:.1f}" height="{rel_h:.1f}" rx="16" fill="{theme.rel_bg}" stroke="{theme.rel_border}" stroke-width="2.0"/>
  <text x="{rel_x + 22:.1f}" y="{rel_y + 44:.1f}" font-size="26" font-weight="900" letter-spacing="0.4" fill="{theme.good}">RELATIVE</text>
  <text x="{rel_x + 22:.1f}" y="{rel_y + 72:.1f}" font-size="17" font-weight="600" fill="{theme.muted}">Fast research iteration — don't let the loss break your comparison</text>

  <!-- Four Compact Stress-Test Cards -->
  {c1}
  {c2}
  {c3}
  {c4}

  <!-- Right Action Strip -->
  <rect x="{rel_x + 20:.1f}" y="{strip_y:.1f}" width="{rel_w - 40:.1f}" height="{strip_h:.1f}" rx="10" fill="{theme.rel_strip_bg}"/>
  <text x="{rel_x + rel_w / 2:.1f}" y="{strip_y + 30:.1f}" text-anchor="middle" font-size="16" font-weight="700" fill="{theme.rel_strip_fg}">Start with MMSE-LW + paired head — zero λ to tune, then check if conclusions hold</text>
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
        f"  ABSOLUTE (ImageNette BN): SIGReg={d.img_sigreg_bn:.2f}% vs MMSE-LW={d.img_mmse_bn:.2f}% "
        f"(gap={d.img_sigreg_bn - d.img_mmse_bn:.2f} pp)\n"
        f"  New domain (Text BN):     MMSE-LW={d.domain_mmse:.1f}% vs Fixed SIGReg={d.domain_sigreg:.1f}%\n"
        f"  Small batch (B=32):       MMSE-LW={d.small_b_mmse:.1f}% vs Half SIGReg={d.small_b_sigreg:.1f}%\n"
        f"  Data mix (UCR):           MMSE-LW={d.ts_mmse_delta:+.2f} pp vs Angular MMD={d.ts_ang_delta:+.2f} pp\n"
        f"  Swap head (BN->LN):       MMSE-LW={d.swap_mmse_delta:+.2f} pp vs Shared Gauss={d.swap_sg_delta:+.2f} pp"
    )


if __name__ == "__main__":
    main()

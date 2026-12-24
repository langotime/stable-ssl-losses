#!/usr/bin/env python3
"""Generate clean, high-contrast light and dark README hero figures (1280x640)
comparing stable zero-sweep SSL losses vs. fixed SIGReg across four real stress tests:
domain shift, small batch (B=32), data-mixture hypothesis, and long horizon (20k steps).

All plotted scores are computed directly from archived benchmark files in benchmarks/.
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
    card_bg: str
    card_border: str
    track: str
    zero_line: str
    title: str
    subtitle: str
    label: str
    muted: str
    good: str
    good_pill_bg: str
    good_pill_fg: str
    bad: str
    bad_pill_bg: str
    bad_pill_fg: str
    footer_bg: str
    footer_fg: str
    footer_accent: str


LIGHT = Theme(
    name="light",
    bg="#F8FAFC",
    frame_bg="#FFFFFF",
    frame_border="#E2E8F0",
    card_bg="#F8FAFC",
    card_border="#E2E8F0",
    track="#E2E8F0",
    zero_line="#94A3B8",
    title="#0F172A",
    subtitle="#475569",
    label="#0F172A",
    muted="#64748B",
    good="#0D9488",
    good_pill_bg="#CCFBF1",
    good_pill_fg="#0F766E",
    bad="#DC2626",
    bad_pill_bg="#FEE2E2",
    bad_pill_fg="#B91C1C",
    footer_bg="#0F172A",
    footer_fg="#E2E8F0",
    footer_accent="#5EEAD4",
)

DARK = Theme(
    name="dark",
    bg="#0D1117",
    frame_bg="#161B22",
    frame_border="#30363D",
    card_bg="#0D1117",
    card_border="#30363D",
    track="#21262D",
    zero_line="#6E7681",
    title="#F0F6FC",
    subtitle="#8B949E",
    label="#F0F6FC",
    muted="#8B949E",
    good="#2DD4BF",
    good_pill_bg="#134E4A",
    good_pill_fg="#5EEAD4",
    bad="#F87171",
    bad_pill_bg="#450A0A",
    bad_pill_fg="#FCA5A5",
    footer_bg="#0D1117",
    footer_fg="#C9D1D9",
    footer_accent="#5EEAD4",
)


@dataclass(frozen=True)
class HeroData:
    # 1. Domain shift (BN, lambda=0.02 -> text paraphrase R@1)
    domain_stable: float
    domain_sigreg: float
    # 2. Small batch (B=32, scratch text -> 5-attr exact acc)
    small_b_stable: float
    small_b_sigreg: float
    # 3. Data hypothesis (1D Time Series UCR mixed - real pp)
    ts_stable_delta: float
    ts_sigreg_delta: float
    # 4. Long horizon (20k-step text, 18 runs each -> paraphrase R@1)
    long_stable: float
    long_sigreg: float


def load_data() -> HeroData:
    with TEXT_CSV.open(encoding="utf-8", newline="") as f:
        text_rows = list(csv.DictReader(f))
    by_ref = {r["reference"]: r for r in text_rows}

    def text_mean(refs: tuple[str, ...], col: str) -> float:
        missing = [r for r in refs if r not in by_ref]
        if missing:
            raise ValueError(f"Missing text rows: {missing}")
        return sum(float(by_ref[r][col]) for r in refs) / len(refs)

    domain_stable = text_mean(
        (
            "text-paramfree-sweep/warm-mmse-lw-bn-b128-s42",
            "text-paramfree-sweep/warm-logdet-snr-bn-b128-s42",
            "text-paramfree-sweep/warm-ccpr-exact-b1-bn-b128-s42",
        ),
        "para_cw_cos_r1_pct",
    )
    domain_sigreg = text_mean(
        (
            "text-warm-controls-and-sweeps/fixed-sigreg-l0p02-bn-b128-s42",
            "text-warm-controls-and-sweeps/fixed-sigreg-l0p02-bn-b128-s43",
        ),
        "para_cw_cos_r1_pct",
    )

    small_b_stable = text_mean(
        (
            "text-scratch-b32-singularity/scratch-b32-mmse-lw-ln-s42",
            "text-scratch-b32-singularity/scratch-b32-logdet-snr-ln-s42",
            "text-scratch-b32-singularity/scratch-b32-ccpr-exact-b1-ln-s42",
        ),
        "clf_tech_l12_zstd_exact5_all_pct",
    )
    small_b_sigreg = text_mean(
        ("text-scratch-b32-singularity/scratch-b32-sigreg-hist-ln-s42",),
        "clf_tech_l12_zstd_exact5_all_pct",
    )

    swd_20k = [
        float(r["para_cw_cos_r1_pct"])
        for r in text_rows
        if r["reference"].startswith("text-scratch-20k-ln/") and "swd" in r["reference"]
    ]
    sig_20k = [
        float(r["para_cw_cos_r1_pct"])
        for r in text_rows
        if r["reference"].startswith("text-scratch-20k-ln/") and "sigreg" in r["reference"]
    ]
    if len(swd_20k) != 18 or len(sig_20k) != 18:
        raise ValueError(f"Expected 18/18 20k runs, got {len(swd_20k)}/{len(sig_20k)}")
    long_stable = sum(swd_20k) / len(swd_20k)
    long_sigreg = sum(sig_20k) / len(sig_20k)

    # Time-series UCR mixed minus real on L8 (2 seeds)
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

    ts_stable_delta = (mix_delta("mmse_lw") + mix_delta("logdet_snr")) / 2.0
    ts_sigreg_delta = mix_delta("sigreg")

    return HeroData(
        domain_stable=domain_stable,
        domain_sigreg=domain_sigreg,
        small_b_stable=small_b_stable,
        small_b_sigreg=small_b_sigreg,
        ts_stable_delta=ts_stable_delta,
        ts_sigreg_delta=ts_sigreg_delta,
        long_stable=long_stable,
        long_sigreg=long_sigreg,
    )


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    bg: str,
    fg: str,
    font_size: float = 13.5,
) -> str:
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.36
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" fill="{bg}"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-size="{font_size}" '
        f'font-weight="700" fill="{fg}">{escape(text)}</text>'
    )


def _bar_card(
    theme: Theme,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    badge: str,
    good_label: str,
    good_val: float,
    bad_label: str,
    bad_val: float,
    scale_max: float = 100.0,
) -> str:
    pad = 24.0
    bar_x = x + pad + 142.0
    bar_w = w - 2 * pad - 142.0 - 66.0
    bar_h = 22.0

    good_w = max(8.0, bar_w * (good_val / scale_max))
    bad_w = max(8.0, bar_w * (bad_val / scale_max))
    badge_w = max(112.0, len(badge) * 7.8 + 24.0)

    y_row1 = y + 86.0
    y_row2 = y + 130.0

    return "\n  ".join(
        [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="14" '
            f'fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.4"/>',
            f'<text x="{x + pad:.1f}" y="{y + 34:.1f}" font-size="20" font-weight="800" '
            f'letter-spacing="-0.3" fill="{theme.label}">{escape(title)}</text>',
            f'<text x="{x + pad:.1f}" y="{y + 56:.1f}" font-size="13.5" font-weight="500" '
            f'fill="{theme.muted}">{escape(subtitle)}</text>',
            _pill(x + w - pad - badge_w, y + 18, badge_w, 26, badge, theme.good_pill_bg, theme.good_pill_fg),
            # Row 1 — Stable
            f'<text x="{bar_x - 12:.1f}" y="{y_row1 + 16:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="700" fill="{theme.label}">{escape(good_label)}</text>',
            f'<rect x="{bar_x:.1f}" y="{y_row1:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'rx="6" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y_row1:.1f}" width="{good_w:.1f}" height="{bar_h:.1f}" '
            f'rx="6" fill="{theme.good}"/>',
            f'<text x="{x + w - pad:.1f}" y="{y_row1 + 17:.1f}" text-anchor="end" font-size="19" '
            f'font-weight="800" fill="{theme.good}">{round(good_val)}%</text>',
            # Row 2 — Fixed SIGReg
            f'<text x="{bar_x - 12:.1f}" y="{y_row2 + 16:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="600" fill="{theme.muted}">{escape(bad_label)}</text>',
            f'<rect x="{bar_x:.1f}" y="{y_row2:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'rx="6" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y_row2:.1f}" width="{bad_w:.1f}" height="{bar_h:.1f}" '
            f'rx="6" fill="{theme.bad}"/>',
            f'<text x="{x + w - pad:.1f}" y="{y_row2 + 17:.1f}" text-anchor="end" font-size="19" '
            f'font-weight="800" fill="{theme.bad}">{round(bad_val)}%</text>',
        ]
    )


def _sign_flip_card(
    theme: Theme,
    x: float,
    y: float,
    w: float,
    h: float,
    good_delta: float,
    bad_delta: float,
) -> str:
    pad = 24.0
    bar_x = x + pad + 142.0
    bar_w = w - 2 * pad - 142.0 - 92.0
    bar_h = 22.0
    # Zero line sits 28% from left of bar zone so negative bar is clearly left of zero
    zero_x = bar_x + bar_w * 0.28
    span_pp = 5.0  # right side covers 0 -> +5 pp
    px_per_pp = (bar_w * 0.72) / span_pp

    good_w = max(10.0, good_delta * px_per_pp)
    bad_w = max(10.0, abs(bad_delta) * px_per_pp)
    badge = "Opposite answer"
    badge_w = max(112.0, len(badge) * 7.8 + 24.0)

    y_row1 = y + 86.0
    y_row2 = y + 130.0
    good_txt = f"+{round(good_delta)} pp · YES"
    bad_txt = f"{bad_delta:+.1f} pp · NO".replace("-", "−")

    return "\n  ".join(
        [
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="14" '
            f'fill="{theme.card_bg}" stroke="{theme.card_border}" stroke-width="1.4"/>',
            f'<text x="{x + pad:.1f}" y="{y + 34:.1f}" font-size="20" font-weight="800" '
            f'letter-spacing="-0.3" fill="{theme.label}">Data hypothesis</text>',
            f'<text x="{x + pad:.1f}" y="{y + 56:.1f}" font-size="13.5" font-weight="500" '
            f'fill="{theme.muted}">Does mixing synthetic + real help UCR?</text>',
            _pill(x + w - pad - badge_w, y + 18, badge_w, 26, badge, theme.bad_pill_bg, theme.bad_pill_fg),
            # Track backgrounds
            f'<rect x="{bar_x:.1f}" y="{y_row1:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'rx="6" fill="{theme.track}"/>',
            f'<rect x="{bar_x:.1f}" y="{y_row2:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'rx="6" fill="{theme.track}"/>',
            # Diverging bars around zero
            f'<rect x="{zero_x:.1f}" y="{y_row1:.1f}" width="{good_w:.1f}" height="{bar_h:.1f}" '
            f'rx="5" fill="{theme.good}"/>',
            f'<rect x="{zero_x - bad_w:.1f}" y="{y_row2:.1f}" width="{bad_w:.1f}" height="{bar_h:.1f}" '
            f'rx="5" fill="{theme.bad}"/>',
            # Crisp 0-axis line
            f'<line x1="{zero_x:.1f}" y1="{y_row1 - 8:.1f}" x2="{zero_x:.1f}" y2="{y_row2 + bar_h + 8:.1f}" '
            f'stroke="{theme.zero_line}" stroke-width="2"/>',
            f'<text x="{zero_x:.1f}" y="{y_row2 + bar_h + 22:.1f}" text-anchor="middle" font-size="11.5" '
            f'font-weight="700" fill="{theme.muted}">0</text>',
            # Labels left
            f'<text x="{bar_x - 12:.1f}" y="{y_row1 + 16:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="700" fill="{theme.label}">Stable losses</text>',
            f'<text x="{bar_x - 12:.1f}" y="{y_row2 + 16:.1f}" text-anchor="end" font-size="14.5" '
            f'font-weight="600" fill="{theme.muted}">Fixed SIGReg</text>',
            # Outcomes right
            f'<text x="{x + w - pad:.1f}" y="{y_row1 + 16.5:.1f}" text-anchor="end" font-size="15.5" '
            f'font-weight="800" fill="{theme.good}">{escape(good_txt)}</text>',
            f'<text x="{x + w - pad:.1f}" y="{y_row2 + 16.5:.1f}" text-anchor="end" font-size="15.5" '
            f'font-weight="800" fill="{theme.bad}">{escape(bad_txt)}</text>',
        ]
    )


def build_svg(theme: Theme, d: HeroData) -> str:
    w, h = 1280, 640
    gap_x = 20.0
    gap_y = 18.0
    x0 = 56.0
    y0 = 148.0
    card_w = (w - 2 * x0 - gap_x) / 2.0
    card_h = 182.0

    c1 = _bar_card(
        theme,
        x0,
        y0,
        card_w,
        card_h,
        title="Domain shift",
        subtitle="Images → Text · same λ = 0.02 · both BN",
        badge=f"+{round(d.domain_stable) - round(d.domain_sigreg)} pp · no λ sweep",
        good_label="Stable losses",
        good_val=d.domain_stable,
        bad_label="Fixed SIGReg",
        bad_val=d.domain_sigreg,
    )
    c2 = _bar_card(
        theme,
        x0 + card_w + gap_x,
        y0,
        card_w,
        card_h,
        title="Small batch (B = 32)",
        subtitle="From-scratch text · 5-attr exact match",
        badge=f"+{round(d.small_b_stable) - round(d.small_b_sigreg)} pp · no collapse",
        good_label="Stable losses",
        good_val=d.small_b_stable,
        bad_label="Fixed SIGReg",
        bad_val=d.small_b_sigreg,
    )
    c3 = _sign_flip_card(
        theme,
        x0,
        y0 + card_h + gap_y,
        card_w,
        card_h,
        good_delta=d.ts_stable_delta,
        bad_delta=d.ts_sigreg_delta,
    )
    c4 = _bar_card(
        theme,
        x0 + card_w + gap_x,
        y0 + card_h + gap_y,
        card_w,
        card_h,
        title="Long horizon (20k steps)",
        subtitle="18 runs each · paraphrase R@1",
        badge="18 / 18 runs",
        good_label="Sph. log-SWD",
        good_val=d.long_stable,
        bad_label="Sph. log-SIGReg",
        bad_val=d.long_sigreg,
        scale_max=100.0,
    )

    footer_y = y0 + 2 * card_h + gap_y + 20.0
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
  <rect x="24" y="20" width="{w - 48}" height="{h - 40}" rx="20" fill="{theme.frame_bg}" stroke="{theme.frame_border}" stroke-width="1.5"/>

  <!-- Header -->
  <text x="{x0:.0f}" y="74" font-size="34" font-weight="800" letter-spacing="-0.6" fill="{theme.title}">Zero tuning. Stable answers across stress tests.</text>
  <text x="{x0:.0f}" y="108" font-size="17" font-weight="500" fill="{theme.subtitle}">When you change domain, batch size, data mix, or horizon without re-tuning λ</text>

  <!-- Legend (top right) -->
  <circle cx="{w - 352}" cy="102" r="6" fill="{theme.good}"/>
  <text x="{w - 339}" y="108" font-size="15" font-weight="700" fill="{theme.good}">Stable zero-sweep</text>
  <circle cx="{w - 178}" cy="102" r="6" fill="{theme.bad}"/>
  <text x="{w - 165}" y="108" font-size="15" font-weight="700" fill="{theme.bad}">Fixed SIGReg</text>

  <!-- 2x2 Stress Test Cards -->
  {c1}
  {c2}
  {c3}
  {c4}

  <!-- Bottom Punchline Bar (Absolute vs Relative) -->
  <rect x="{x0:.0f}" y="{footer_y:.1f}" width="{w - 2 * x0:.0f}" height="52" rx="12" fill="{theme.footer_bg}"/>
  <text x="{w / 2:.0f}" y="{footer_y + 31.5:.1f}" text-anchor="middle" font-size="15.5" font-weight="600" fill="{theme.footer_fg}">
    <tspan fill="{theme.footer_accent}" font-weight="800">Chasing SoTA?</tspan> Tune λ for the last 2 pp.   ·   <tspan fill="{theme.footer_accent}" font-weight="800">Testing research ideas?</tspan> Start with a zero-sweep loss that won't flip your answer.
  </text>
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
        f"  Domain shift:   {d.domain_stable:.1f}% vs {d.domain_sigreg:.1f}%\n"
        f"  Small batch:    {d.small_b_stable:.1f}% vs {d.small_b_sigreg:.1f}%\n"
        f"  Data mix (UCR): {d.ts_stable_delta:+.2f} pp vs {d.ts_sigreg_delta:+.2f} pp\n"
        f"  Long horizon:   {d.long_stable:.1f}% vs {d.long_sigreg:.1f}%"
    )


if __name__ == "__main__":
    main()

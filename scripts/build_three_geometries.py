#!/usr/bin/env python3
"""Generate a clean, easily editable publication-grade SVG comparing the 3 SSL anti-collapse geometries."""

from __future__ import annotations

import math
from html import escape
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SVG_PATH = ASSETS_DIR / "ssl_three_geometries.svg"

TITLE = "Three Families of Anti-Collapse SSL Objectives"
SUBTITLE = "All multi-view losses pull views together — they differ on how they constrain vector length & feature scales"

INSIGHT_LABEL = "Why this matters:"
INSIGHT_TEXT = (
    "In high dimensions, a standard Gaussian cloud and a sphere have nearly the same static shape. "
    "The real split is radial gradients: pulling on vector length helps from-scratch BN image encoders, "
    "but fights LayerNorm and pretrained representations."
)


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fill: str,
    text_color: str = "#FFFFFF",
    font_size: float = 12.5,
    font_weight: str = "600",
    rx: float = 7,
) -> str:
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.35
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"/>'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" font-size="{font_size}" '
        f'font-weight="{font_weight}" fill="{text_color}">{escape(text)}</text>'
    )


def _cov_snr_diagram(cx: float, cy: float) -> str:
    """Schematic 1: Anisotropic clusters — large between-example spread vs small within-view clusters."""
    # Coordinate axes (free scales: elongated x-axis vs shorter y-axis)
    parts = [
        f'<line x1="{cx - 125}" y1="{cy}" x2="{cx + 125}" y2="{cy}" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4 4"/>',
        f'<line x1="{cx}" y1="{cy - 82}" x2="{cx}" y2="{cy + 82}" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4 4"/>',
        # Outer anisotropic signal ellipse (elongated to show scales are FREE)
        f'<ellipse cx="{cx}" cy="{cy}" rx="112" ry="62" transform="rotate(-14 {cx} {cy})" '
        f'fill="#F0FDFA" fill-opacity="0.7" stroke="#0D9488" stroke-width="1.8" stroke-dasharray="6 4"/>',
    ]
    # 4 example clusters (each has tight within-view dots inside a small dashed circle)
    clusters = [
        (cx - 72, cy + 18, "#0F766E"),
        (cx - 18, cy - 36, "#0D9488"),
        (cx + 76, cy - 16, "#14B8A6"),
        (cx + 22, cy + 36, "#0F766E"),
    ]
    offsets = [(-7, -4), (6, -5), (1, 7), (-4, 4)]
    for x, y, col in clusters:
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="16" fill="{col}" fill-opacity="0.14" '
            f'stroke="{col}" stroke-width="1.3"/>'
        )
        for dx, dy in offsets:
            parts.append(f'<circle cx="{x + dx}" cy="{y + dy}" r="3.2" fill="{col}"/>')

    # Double-headed arrow showing between-example signal (S_B)
    parts.append(
        f'<line x1="{cx - 54}" y1="{cy + 12}" x2="{cx + 58}" y2="{cy - 12}" '
        f'stroke="#0F766E" stroke-width="2" marker-start="url(#arr-teal-rev)" marker-end="url(#arr-teal)"/>'
    )
    # Compact labels cleanly outside ellipse
    parts.append(
        f'<rect x="{cx - 56}" y="{cy - 15}" width="112" height="20" rx="5" fill="#FFFFFF" fill-opacity="0.95"/>'
        f'<text x="{cx}" y="{cy - 1}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F766E">Between-signal</text>'
    )
    parts.append(
        f'<text x="{cx}" y="{cy + 85}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0F766E">'
        f'Tight view clusters · feature scales stay free</text>'
    )
    return "\n    ".join(parts)


def _spherical_diagram(cx: float, cy: float) -> str:
    """Schematic 2: Unit circle ||u|| = 1 with tangential repulsion arrows only (radial grad = 0)."""
    r = 62
    parts = [
        # Subtle origin cross
        f'<line x1="{cx - 8}" y1="{cy}" x2="{cx + 8}" y2="{cy}" stroke="#CBD5E1" stroke-width="1.2"/>',
        f'<line x1="{cx}" y1="{cy - 8}" x2="{cx}" y2="{cy + 8}" stroke="#CBD5E1" stroke-width="1.2"/>',
        # Unit sphere ring
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#EEF2FF" fill-opacity="0.45" stroke="#4F46E5" stroke-width="2.2"/>',
        # Clean radius vector to bottom-right
        f'<line x1="{cx}" y1="{cy}" x2="{cx + r * 0.707:.1f}" y2="{cy + r * 0.707:.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="3 3"/>',
        f'<text x="{cx + 76}" y="{cy + 58}" font-size="11.5" font-weight="700" fill="#4338CA">‖u‖ = 1</text>',
    ]
    # Dots placed evenly around circle + short tangential arrows showing pure angular spread
    angles_deg = [-145, -75, -10, 115, 170]
    for deg in angles_deg:
        # Small pair of aligned views on the circle
        for d_deg in (-4.5, 4.5):
            r2 = math.radians(deg + d_deg)
            parts.append(
                f'<circle cx="{cx + r * math.cos(r2):.1f}" cy="{cy + r * math.sin(r2):.1f}" r="3.6" fill="#4F46E5"/>'
            )
        # Tangential arrow slightly outside the circle
        r_arc = r + 13
        a1 = math.radians(deg - 15)
        a2 = math.radians(deg + 15)
        x1, y1 = cx + r_arc * math.cos(a1), cy + r_arc * math.sin(a1)
        x2, y2 = cx + r_arc * math.cos(a2), cy + r_arc * math.sin(a2)
        parts.append(
            f'<path d="M {x1:.1f} {y1:.1f} A {r_arc} {r_arc} 0 0 1 {x2:.1f} {y2:.1f}" '
            f'fill="none" stroke="#6366F1" stroke-width="1.6" marker-end="url(#arr-indigo)"/>'
        )
    parts.append(
        f'<text x="{cx}" y="{cy - 14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4338CA">Tangential only</text>'
        f'<text x="{cx}" y="{cy + 2}" text-anchor="middle" font-size="11" fill="#64748B">(zero radial grad)</text>'
        f'<text x="{cx}" y="{cy + 91}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#4338CA">'
        f'Norms removed before loss</text>'
    )
    return "\n    ".join(parts)


def _gaussian_diagram(cx: float, cy: float) -> str:
    """Schematic 3: High-D Gaussian shell (donut/annulus around r ≈ √D) with radial inward & outward pull."""
    r_outer = 68
    r_mid = 54
    r_inner = 38
    parts = [
        # Soft outer boundary & warm donut/annulus band (high-D Gaussian shell!)
        f'<circle cx="{cx}" cy="{cy}" r="{r_outer}" fill="#FEF3C7" fill-opacity="0.85" stroke="#F59E0B" stroke-width="1.3" stroke-dasharray="4 4"/>',
        # Thick glowing density ring at r ≈ √D
        f'<circle cx="{cx}" cy="{cy}" r="{r_mid}" fill="none" stroke="#F59E0B" stroke-opacity="0.32" stroke-width="22"/>',
        # Hollow center (very low mass near 0 in high D!)
        f'<circle cx="{cx}" cy="{cy}" r="{r_inner}" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.2" stroke-dasharray="3 3"/>',
        # Subtle origin dot
        f'<circle cx="{cx}" cy="{cy}" r="2.2" fill="#CBD5E1"/>',
    ]
    # Points concentrated inside the donut shell (r in [46, 62]), NOT at the center
    shell_pts = [
        (-160, 52), (-128, 57), (-95, 51), (-62, 56), (-28, 53),
        (5, 58), (38, 50), (72, 55), (108, 52), (144, 57), (175, 54),
        (-112, 47), (-45, 60), (22, 48), (92, 59), (160, 48),
    ]
    for deg, rad_len in shell_pts:
        rad = math.radians(deg)
        parts.append(
            f'<circle cx="{cx + rad_len * math.cos(rad):.1f}" cy="{cy + rad_len * math.sin(rad):.1f}" '
            f'r="3.2" fill="#B45309"/>'
        )

    # Radial inward arrows from outside pulling norms INTO the shell
    for deg in (-145, -35, 35, 145):
        rad = math.radians(deg)
        x1, y1 = cx + 92 * math.cos(rad), cy + 92 * math.sin(rad)
        x2, y2 = cx + 69 * math.cos(rad), cy + 69 * math.sin(rad)
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#D97706" stroke-width="2" marker-end="url(#arr-amber)"/>'
        )
    # Radial outward arrows from the hollow center pushing norms OUT into the shell
    for deg in (-90, 90, 0, 180):
        rad = math.radians(deg)
        x1, y1 = cx + 10 * math.cos(rad), cy + 10 * math.sin(rad)
        x2, y2 = cx + 36 * math.cos(rad), cy + 36 * math.sin(rad)
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#D97706" stroke-width="1.9" marker-end="url(#arr-amber)"/>'
        )
    parts.append(
        f'<text x="{cx}" y="{cy + 91}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#B45309">'
        f'High-D shell (r ≈ √D) · radial + angular pull</text>'
    )
    return "\n    ".join(parts)


def _render_card(
    x: float,
    y: float,
    w: float,
    h: float,
    num: str,
    title: str,
    accent: str,
    soft_bg: str,
    schematic_svg: str,
    rows: list[tuple[str, str]],
    examples: list[str],
) -> str:
    clip_id = f"card_clip_{num}"
    parts: list[str] = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2" filter="url(#shadow)"/>',
        f'<clipPath id="{clip_id}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14"/></clipPath>',
        f'<rect x="{x}" y="{y}" width="{w}" height="6" fill="{accent}" clip-path="url(#{clip_id})"/>',
        # Header badge + title
        _pill(x + 22, y + 22, 30, 28, num, accent, "#FFFFFF", font_size=14, font_weight="700", rx=7),
        f'<text x="{x + 62}" y="{y + 42}" font-size="19" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        # Schematic viewport box
        f'<rect x="{x + 22}" y="{y + 62}" width="{w - 44}" height="196" rx="10" fill="{soft_bg}" stroke="#E2E8F0" stroke-width="1"/>',
        schematic_svg,
    ]

    # Key-value rows below schematic
    ry = y + 286
    for idx, (k, v) in enumerate(rows):
        if idx > 0:
            parts.append(
                f'<line x1="{x + 22}" y1="{ry - 18}" x2="{x + w - 22}" y2="{ry - 18}" stroke="#F1F5F9" stroke-width="1"/>'
            )
        parts.append(
            f'<text x="{x + 22}" y="{ry}" font-size="13" font-weight="700" fill="#64748B">{escape(k)}</text>'
            f'<text x="{x + 22}" y="{ry + 19}" font-size="14" font-weight="500" fill="#1E293B">{escape(v)}</text>'
        )
        ry += 52

    # Examples row at bottom of card
    ey = y + h - 46
    parts.append(
        f'<line x1="{x + 22}" y1="{ey - 12}" x2="{x + w - 22}" y2="{ey - 12}" stroke="#E2E8F0" stroke-width="1"/>'
    )
    ex = x + 22
    for ex_name in examples:
        pw = max(72, len(ex_name) * 7.8 + 20)
        parts.append(_pill(ex, ey, pw, 26, ex_name, soft_bg, accent, font_size=12, font_weight="700", rx=6))
        ex += pw + 8

    return "\n  ".join(parts)


def build_svg() -> str:
    w, h = 1440, 720
    card_w = 424
    card_h = 492
    gap = 28
    x0 = 56
    y0 = 118

    c1 = _render_card(
        x=x0,
        y=y0,
        w=card_w,
        h=card_h,
        num="1",
        title="Covariance SNR",
        accent="#0D9488",
        soft_bg="#F0FDFA",
        schematic_svg=_cov_snr_diagram(x0 + card_w / 2, y0 + 154),
        rows=[
            ("WHAT IT CONTROLS", "Between-example signal vs. within-view noise"),
            ("VECTOR LENGTH", "Free — scale-invariant ratio (no radial fight)"),
            ("PRACTICAL SWEET SPOT", "BN or LN, warm-starts, small batches (D ≤ 512)"),
        ],
        examples=["MMSE-LW", "Log-Det SNR"],
    )

    x1 = x0 + card_w + gap
    c2 = _render_card(
        x=x1,
        y=y0,
        w=card_w,
        h=card_h,
        num="2",
        title="Spherical",
        accent="#4F46E5",
        soft_bg="#EEF2FF",
        schematic_svg=_spherical_diagram(x1 + card_w / 2, y0 + 154),
        rows=[
            ("WHAT IT CONTROLS", "Directions on the unit sphere (‖u‖ = 1)"),
            ("VECTOR LENGTH", "Normalized out before loss (zero radial pull)"),
            ("PRACTICAL SWEET SPOT", "Wide D ≥ 1024, long-tail images, 10k+ runs"),
        ],
        examples=["CC-PR", "Spherical log-SWD", "log-SIGReg"],
    )

    x2 = x1 + card_w + gap
    c3 = _render_card(
        x=x2,
        y=y0,
        w=card_w,
        h=card_h,
        num="3",
        title="Gaussian Matching",
        accent="#D97706",
        soft_bg="#FFFBEB",
        schematic_svg=_gaussian_diagram(x2 + card_w / 2, y0 + 154),
        rows=[
            ("WHAT IT CONTROLS", "Full batch distribution toward isotropic N(0, I)"),
            ("VECTOR LENGTH", "Actively pulled inward & outward (radial + angular)"),
            ("PRACTICAL SWEET SPOT", "Balanced images from scratch (BN, large batch)"),
        ],
        examples=["Shared Gauss.", "SIGReg", "VISReg"],
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <style>
      text {{
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Segoe UI", Helvetica, Arial, sans-serif;
      }}
    </style>
    <filter id="shadow" x="-5%" y="-8%" width="110%" height="120%">
      <feDropShadow dx="0" dy="3" stdDeviation="6" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F766E"/>
    </marker>
    <marker id="arr-teal-rev" viewBox="0 0 10 10" refX="2" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 9 1.5 L 1.5 5 L 9 8.5 z" fill="#0F766E"/>
    </marker>
    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#6366F1"/>
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
  </defs>

  <rect width="{w}" height="{h}" fill="#F8FAFC"/>

  <!-- Header -->
  <text x="56" y="56" font-size="30" font-weight="700" letter-spacing="-0.4" fill="#0F172A">{escape(TITLE)}</text>
  <text x="56" y="86" font-size="16" fill="#475569">{escape(SUBTITLE)}</text>

  <!-- Three Geometry Cards -->
  {c1}
  {c2}
  {c3}

  <!-- Bottom Key Insight Strip -->
  <rect x="56" y="632" width="1328" height="62" rx="12" fill="#1E293B"/>
  <text x="80" y="658" font-size="14" font-weight="700" fill="#5EEAD4">{escape(INSIGHT_LABEL)}</text>
  <text x="208" y="658" font-size="14" font-weight="400" fill="#F1F5F9">In high dimensions, a standard Gaussian cloud and a sphere share nearly the same static shape. The practical split is</text>
  <text x="80" y="679" font-size="14" font-weight="600" fill="#FFFFFF">radial gradients:</text>
  <text x="192" y="679" font-size="14" font-weight="400" fill="#E2E8F0">actively pulling on vector length helps from-scratch BatchNorm image encoders, but fights LayerNorm and pretrained representations.</text>
</svg>
"""


def main() -> None:
    SVG_PATH.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote {SVG_PATH}")


if __name__ == "__main__":
    main()

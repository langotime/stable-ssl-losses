#!/usr/bin/env python3
"""Generate a clean, easily editable publication-grade SVG decision tree for multi-view JEPA / SSL losses."""

from __future__ import annotations

from html import escape
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SVG_PATH = ASSETS_DIR / "ssl_loss_decision_tree.svg"

# ---------------------------------------------------------------------------
# Editable content specification — change any label here and re-run!
# ---------------------------------------------------------------------------
TITLE = "Multi-View JEPA / SSL Loss Decision Tree"
SUBTITLE = "Start with MMSE-LW + its paired training projector (design_projector) — specialize only when needed"

ROOT_QUESTION = "Step 0: Do your augmentations preserve target semantics?"

SKIP_BOX = {
    "title": "Skip Multi-View Invariance",
    "lead": "Use masked or future latent prediction:",
    "methods": "I-JEPA  ·  V-JEPA  ·  LeWorldModel  ·  MAE",
    "note": "e.g., forecasting, video, world models, or label-distorting views",
}

STEP1_QUESTION = "Start with the default recipe, or specialize?"

# (condition_text, pill_label, pill_width)
ZERO_SWEEP_ROWS: list[tuple[str, str, int]] = [
    ("General default (text, images, small B, 1D TS)", "MMSE-LW + design_projector", 216),
    ("Cheapest O(D) baseline or wide D on small B", "CC-PR (exact_b1)", 148),
    ("Balanced images from scratch (large B, zero λ)", "Shared Gauss. + BN head", 204),
]

SPECIALIZED_ROWS: list[tuple[str, str, int]] = [
    ("Imbalanced / long-tail images (optional alt.)", "Spherical log-SWD / VISReg*", 236),
    ("Peak balanced images (large B, tune λ)", "SIGReg (LeJEPA, λ=0.02) + BN", 236),
    ("Clean known negatives (instance retrieval)", "InfoNCE / SimCLR*", 168),
    ("Head BN unavailable (tiny micro-batch / grad accum)", "MMSE-LW + norm='none'", 198),
]


def _pill(
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fill: str,
    text_color: str = "#FFFFFF",
    font_size: float = 13.5,
    font_weight: str = "600",
    rx: float = 8,
    stroke: str | None = None,
) -> str:
    stroke_attr = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.35
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}"{stroke_attr}/>\n'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
        f'font-size="{font_size}" font-weight="{font_weight}" fill="{text_color}">'
        f"{escape(text)}</text>"
    )


def _render_panel(
    x: float,
    y: float,
    w: float,
    h: float,
    badge_text: str,
    badge_w: float,
    accent: str,
    rows: list[tuple[str, str, int]],
    subtitle: str | None = None,
) -> str:
    parts: list[str] = []
    # Card shell with subtle shadow
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" '
        f'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2" filter="url(#shadow)"/>'
    )
    # Top accent bar clipped cleanly to card top corners
    clip_id = f"clip_{int(x)}_{int(y)}"
    parts.append(
        f'<clipPath id="{clip_id}">'
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14"/>'
        f"</clipPath>"
        f'<rect x="{x}" y="{y}" width="{w}" height="6" fill="{accent}" clip-path="url(#{clip_id})"/>'
    )
    # Header badge
    parts.append(_pill(x + 24, y + 22, badge_w, 30, badge_text, accent, font_size=13.5, rx=7))
    if subtitle:
        parts.append(
            f'<text x="{x + 24 + badge_w + 14}" y="{y + 42}" font-size="13" '
            f'font-style="italic" fill="#64748B">{escape(subtitle)}</text>'
        )

    # Rows
    inner_top = y + 66
    inner_bottom = y + h - 14
    row_h = (inner_bottom - inner_top) / len(rows)
    right_edge = x + w - 24
    left_edge = x + 24

    for idx, (cond, label, pw) in enumerate(rows):
        ry = inner_top + idx * row_h
        cy = ry + row_h / 2
        if idx > 0:
            parts.append(
                f'<line x1="{left_edge}" y1="{ry:.1f}" x2="{right_edge}" y2="{ry:.1f}" '
                f'stroke="#E2E8F0" stroke-width="1"/>'
            )
        # Condition text
        parts.append(
            f'<text x="{left_edge}" y="{cy + 5:.1f}" font-size="14.5" '
            f'font-weight="500" fill="#1E293B">{escape(cond)}</text>'
        )
        # Loss pill on right
        px = right_edge - pw
        ph = 30
        parts.append(_pill(px, cy - ph / 2, pw, ph, label, accent, font_size=13.5, rx=8))
        # Subtle short arrow pointing into pill
        ax2 = px - 10
        ax1 = ax2 - 22
        parts.append(
            f'<line x1="{ax1:.1f}" y1="{cy:.1f}" x2="{ax2:.1f}" y2="{cy:.1f}" '
            f'stroke="{accent}" stroke-width="1.8" stroke-linecap="round"/>'
            f'<polyline points="{ax2 - 6:.1f},{cy - 4.5:.1f} {ax2:.1f},{cy:.1f} '
            f'{ax2 - 6:.1f},{cy + 4.5:.1f}" fill="none" stroke="{accent}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    return "\n  ".join(parts)


def build_svg() -> str:
    w, h = 1440, 862
    left_panel = _render_panel(
        x=56,
        y=502,
        w=652,
        h=286,
        badge_text="General Zero-Sweep Defaults",
        badge_w=236,
        accent="#0D9488",
        rows=ZERO_SWEEP_ROWS,
        subtitle="general → specific",
    )
    right_panel = _render_panel(
        x=732,
        y=502,
        w=652,
        h=286,
        badge_text="Regime-Specialized Objectives",
        badge_w=246,
        accent="#4F46E5",
        rows=SPECIALIZED_ROWS,
        subtitle="*requires λ / τ tuning",
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <style>
      text {{
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Segoe UI", Helvetica, Arial, sans-serif;
      }}
    </style>
    <filter id="shadow" x="-5%" y="-8%" width="110%" height="122%">
      <feDropShadow dx="0" dy="3" stdDeviation="6" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <filter id="shadow-strong" x="-5%" y="-10%" width="110%" height="130%">
      <feDropShadow dx="0" dy="4" stdDeviation="8" flood-color="#0F172A" flood-opacity="0.12"/>
    </filter>
    <marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0D9488"/>
    </marker>
    <marker id="arrow-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#4F46E5"/>
    </marker>
  </defs>

  <!-- Background -->
  <rect width="{w}" height="{h}" fill="#F8FAFC"/>

  <!-- Header -->
  <text x="56" y="62" font-size="31" font-weight="700" letter-spacing="-0.4" fill="#0F172A">{escape(TITLE)}</text>
  <text x="56" y="92" font-size="16.5" font-weight="400" fill="#475569">{escape(SUBTITLE)}</text>

  <!-- Step 0 Root Node -->
  <g filter="url(#shadow-strong)">
    {_pill(410, 126, 620, 54, ROOT_QUESTION, "#1E293B", "#FFFFFF", font_size=18, font_weight="600", rx=12)}
  </g>

  <!-- Connector: Root -> Left (NO) -->
  <path d="M 720 180 L 720 198 Q 720 208 710 208 L 288 208 Q 278 208 278 218 L 278 264"
        fill="none" stroke="#D97706" stroke-width="2.2" marker-end="url(#arrow-amber)"/>
  {_pill(250, 218, 56, 26, "NO", "#D97706", "#FFFFFF", font_size=13, font_weight="700", rx=7)}

  <!-- Connector: Root -> Right (YES) -->
  <path d="M 720 180 L 720 198 Q 720 208 730 208 L 948 208 Q 958 208 958 218 L 958 292"
        fill="none" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arrow-teal)"/>
  {_pill(846, 232, 224, 28, "YES (Multi-View JEPA / SSL)", "#0F766E", "#FFFFFF", font_size=13, font_weight="700", rx=7)}

  <!-- Left Amber Card: Skip Multi-View Invariance -->
  <g filter="url(#shadow)">
    <rect x="56" y="270" width="444" height="142" rx="14" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.5"/>
  </g>
  <text x="80" y="302" font-size="18.5" font-weight="700" fill="#92400E">{escape(SKIP_BOX["title"])}</text>
  <text x="80" y="327" font-size="14.5" font-weight="400" fill="#334155">{escape(SKIP_BOX["lead"])}</text>
  {_pill(80, 340, 396, 34, SKIP_BOX["methods"], "#FEF3C7", "#92400E", font_size=14, font_weight="700", rx=8, stroke="#F59E0B")}
  <text x="80" y="396" font-size="13" fill="#64748B">{escape(SKIP_BOX["note"])}</text>

  <!-- Step 1 Decision Node -->
  <g filter="url(#shadow)">
    <rect x="688" y="298" width="540" height="56" rx="12" fill="#F1F5F9" stroke="#94A3B8" stroke-width="1.4"/>
    <text x="958" y="332" text-anchor="middle" font-size="17.5" font-weight="600" fill="#0F172A">{escape(STEP1_QUESTION)}</text>
  </g>

  <!-- Connector: Step 1 -> Left Panel (General) -->
  <path d="M 958 354 L 958 426 Q 958 436 948 436 L 392 436 Q 382 436 382 446 L 382 496"
        fill="none" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arrow-teal)"/>
  {_pill(334, 452, 96, 26, "GENERAL", "#0D9488", "#FFFFFF", font_size=12.5, font_weight="700", rx=7)}

  <!-- Connector: Step 1 -> Right Panel (Specialized) -->
  <path d="M 958 354 L 958 426 Q 958 436 968 436 L 1048 436 Q 1058 436 1058 446 L 1058 496"
        fill="none" stroke="#4F46E5" stroke-width="2.2" marker-end="url(#arrow-indigo)"/>
  {_pill(1000, 452, 116, 26, "SPECIALIZED", "#4F46E5", "#FFFFFF", font_size=12.5, font_weight="700", rx=7)}

  <!-- Bottom Panels -->
  {left_panel}
  {right_panel}

  <!-- Footer Legend -->
  <line x1="56" y1="812" x2="1384" y2="812" stroke="#E2E8F0" stroke-width="1"/>
  <circle cx="446" cy="836" r="5" fill="#0D9488"/>
  <text x="458" y="841" font-size="13.5" fill="#475569">Zero-sweep defaults</text>
  <circle cx="628" cy="836" r="5" fill="#4F46E5"/>
  <text x="640" y="841" font-size="13.5" fill="#475569">Specialized / tuned</text>
  <circle cx="808" cy="836" r="5" fill="#D97706"/>
  <text x="820" y="841" font-size="13.5" fill="#475569">Outside multi-view invariance</text>
</svg>
"""


def main() -> None:
    SVG_PATH.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote {SVG_PATH}")


if __name__ == "__main__":
    main()

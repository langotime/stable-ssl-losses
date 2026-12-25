#!/usr/bin/env python3
"""Generate a minimal classic block diagram showing the Symmetric Multi-View JEPA / SSL scope."""

from __future__ import annotations

from html import escape
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SVG_PATH = ASSETS_DIR / "ssl_multiview_architecture.svg"

TITLE = "Symmetric Multi-View JEPA / SSL (LeJEPA-style)"
SUBTITLE = "No EMA teacher · No stop-grad · No predictor · No decoder"


def _sub(base: str, sub: str) -> str:
    return (
        f"{escape(base)}"
        f'<tspan baseline-shift="sub" font-size="74%" font-weight="600">{escape(sub)}</tspan>'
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


def _box(
    x: float,
    y: float,
    w: float,
    h: float,
    label_html: str,
    *,
    fill: str = "#FFFFFF",
    stroke: str = "#94A3B8",
    text_color: str = "#0F172A",
    font_size: float = 16.0,
    rx: float = 10,
) -> str:
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.34
    return (
        f'<g filter="url(#shadow)">'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
        f"</g>\n"
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
        f'font-size="{font_size}" font-weight="700" fill="{text_color}">{label_html}</text>'
    )


def build_svg() -> str:
    w, h = 1280, 412

    y_top = 186.0
    y_bot = 316.0
    y_mid = (y_top + y_bot) / 2.0  # 251.0

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <style>
      text {{
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Segoe UI", Helvetica, Arial, sans-serif;
      }}
    </style>
    <filter id="shadow" x="-6%" y="-8%" width="112%" height="122%">
      <feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <filter id="shadow-strong" x="-5%" y="-8%" width="110%" height="122%">
      <feDropShadow dx="0" dy="4" stdDeviation="7" flood-color="#0F172A" flood-opacity="0.10"/>
    </filter>
    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0D9488"/>
    </marker>
    <marker id="arrow-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#4F46E5"/>
    </marker>
  </defs>

  <!-- Background -->
  <rect width="{w}" height="{h}" fill="#F8FAFC"/>

  <!-- Header -->
  <text x="48" y="48" font-size="27" font-weight="700" letter-spacing="-0.4" fill="#0F172A">{escape(TITLE)}</text>
  <text x="48" y="75" font-size="15" font-weight="400" fill="#475569">{escape(SUBTITLE)}</text>

  <!-- Dashed harness enclosure (Projector + Complete Loss) -->
  <rect x="646" y="102" width="586" height="284" rx="16"
        fill="#F0FDFA" stroke="#0D9488" stroke-width="1.8" stroke-dasharray="7 5"/>
  {_pill(664, 114, 196, 25, "THIS REPO (LOSS HARNESS)", "#0F766E", "#FFFFFF", font_size=11, font_weight="700", rx=6)}

  <!-- Input x -->
  {_box(48, y_mid - 30, 82, 60, "x", fill="#FFFFFF", stroke="#94A3B8", font_size=19)}

  <!-- Split x -> x_1, x_V -->
  <line x1="130" y1="{y_mid:.1f}" x2="176" y2="{y_mid:.1f}" stroke="#475569" stroke-width="2"/>
  <path d="M 176 {y_mid:.1f} Q 186 {y_mid:.1f} 186 {y_mid - 10:.1f} L 186 {y_top + 10:.1f} Q 186 {y_top:.1f} 196 {y_top:.1f} L 214 {y_top:.1f}"
        fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <path d="M 176 {y_mid:.1f} Q 186 {y_mid:.1f} 186 {y_mid + 10:.1f} L 186 {y_bot - 10:.1f} Q 186 {y_bot:.1f} 196 {y_bot:.1f} L 214 {y_bot:.1f}"
        fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  {_pill(138, y_mid - 12, 38, 24, "V×", "#E2E8F0", "#334155", font_size=11.5, font_weight="700", rx=6)}

  <!-- Views x_1 ... x_V -->
  {_box(220, y_top - 26, 84, 52, _sub("x", "1"), fill="#FFFFFF", stroke="#CBD5E1", font_size=17)}
  <text x="262" y="{y_mid + 7:.1f}" text-anchor="middle" font-size="22" font-weight="700" fill="#94A3B8">⋮</text>
  {_box(220, y_bot - 26, 84, 52, _sub("x", "V"), fill="#FFFFFF", stroke="#CBD5E1", font_size=17)}

  <!-- Views -> Encoder -->
  <line x1="304" y1="{y_top:.1f}" x2="352" y2="{y_top:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <line x1="304" y1="{y_bot:.1f}" x2="352" y2="{y_bot:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>

  <!-- Shared Encoder f_theta -->
  <line x1="444" y1="{y_top + 28:.1f}" x2="444" y2="{y_bot - 28:.1f}" stroke="#4F46E5" stroke-width="1.8" stroke-dasharray="4 4"/>
  {_box(358, y_top - 28, 172, 56, f"Encoder {_sub('f', 'θ')}", fill="#EEF2FF", stroke="#6366F1", text_color="#1E1B4B", font_size=16)}
  {_box(358, y_bot - 28, 172, 56, f"Encoder {_sub('f', 'θ')}", fill="#EEF2FF", stroke="#6366F1", text_color="#1E1B4B", font_size=16)}
  {_pill(404, y_mid - 12, 80, 24, "shared", "#4F46E5", "#FFFFFF", font_size=11.5, font_weight="700", rx=6)}

  <!-- Encoder -> Projector (H) -->
  <line x1="530" y1="{y_top:.1f}" x2="664" y2="{y_top:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <line x1="530" y1="{y_bot:.1f}" x2="664" y2="{y_bot:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <text x="588" y="{y_top - 14:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#334155">{_sub("H", "1")}</text>
  <text x="588" y="{y_bot - 14:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#334155">{_sub("H", "V")}</text>

  <!-- Downstream eval tap on H -->
  <circle cx="588" cy="{y_bot:.1f}" r="4" fill="#4F46E5"/>
  <path d="M 588 {y_bot:.1f} L 588 362 Q 588 370 580 370 L 552 370"
        fill="none" stroke="#4F46E5" stroke-width="1.8" marker-end="url(#arrow-indigo)"/>
  {_pill(436, 356, 110, 28, "eval on H", "#FFFFFF", "#3730A3", font_size=12.5, font_weight="600", rx=8, stroke="#A5B4FC")}

  <!-- Shared Projector g_phi -->
  <line x1="756" y1="{y_top + 28:.1f}" x2="756" y2="{y_bot - 28:.1f}" stroke="#0D9488" stroke-width="1.8" stroke-dasharray="4 4"/>
  {_box(670, y_top - 28, 172, 56, f"Projector {_sub('g', 'φ')}", fill="#FFFFFF", stroke="#0D9488", text_color="#0F172A", font_size=16)}
  {_box(670, y_bot - 28, 172, 56, f"Projector {_sub('g', 'φ')}", fill="#FFFFFF", stroke="#0D9488", text_color="#0F172A", font_size=16)}
  {_pill(716, y_mid - 12, 80, 24, "shared", "#0D9488", "#FFFFFF", font_size=11.5, font_weight="700", rx=6)}
  <text x="756" y="368" text-anchor="middle" font-size="12" font-style="italic" fill="#0F766E">training only</text>

  <!-- Projector -> Loss (Z) -->
  <path d="M 842 {y_top:.1f} L 870 {y_top:.1f} Q 878 {y_top:.1f} 878 {y_top + 10:.1f} L 878 {y_mid - 10:.1f} Q 878 {y_mid:.1f} 888 {y_mid:.1f} L 966 {y_mid:.1f}"
        fill="none" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arrow-teal)"/>
  <path d="M 842 {y_bot:.1f} L 870 {y_bot:.1f} Q 878 {y_bot:.1f} 878 {y_bot - 10:.1f} L 878 {y_mid + 10:.1f} Q 878 {y_mid:.1f} 888 {y_mid:.1f}"
        fill="none" stroke="#0D9488" stroke-width="2.2"/>
  <text x="860" y="{y_top - 10:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#0F766E">{_sub("Z", "1")}</text>
  <text x="860" y="{y_bot - 10:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#0F766E">{_sub("Z", "V")}</text>
  {_pill(886, y_mid - 13, 72, 26, "(V, B, D)", "#CCFBF1", "#0F766E", font_size=11.5, font_weight="700", rx=6, stroke="#5EEAD4")}

  <!-- Complete Multi-View Loss L(Z) -->
  <g filter="url(#shadow-strong)">
    <rect x="974" y="156" width="234" height="190" rx="14" fill="#FFFFFF" stroke="#0D9488" stroke-width="2"/>
  </g>
  <rect x="974" y="156" width="234" height="40" rx="14" fill="#0D9488"/>
  <rect x="974" y="182" width="234" height="14" fill="#0D9488"/>
  <text x="1091" y="182" text-anchor="middle" font-size="15.5" font-weight="700" fill="#FFFFFF">Loss L(Z)</text>

  {_pill(998, 214, 186, 40, "View Invariance", "#F8FAFC", "#0F172A", font_size=14, font_weight="700", rx=9, stroke="#CBD5E1")}
  <text x="1091" y="275" text-anchor="middle" font-size="16" font-weight="700" fill="#0D9488">+</text>
  {_pill(998, 288, 186, 40, "Anti-Collapse", "#F8FAFC", "#0F172A", font_size=14, font_weight="700", rx=9, stroke="#CBD5E1")}
</svg>
"""


def main() -> None:
    SVG_PATH.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote {SVG_PATH}")


if __name__ == "__main__":
    main()

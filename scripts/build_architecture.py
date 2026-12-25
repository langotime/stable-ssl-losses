#!/usr/bin/env python3
"""Generate a clean publication-grade SVG diagram of the Symmetric Multi-View SSL scope."""

from __future__ import annotations

from html import escape
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SVG_PATH = ASSETS_DIR / "ssl_multiview_architecture.svg"

TITLE = "Scope: Symmetric Multi-View SSL"
SUBTITLE = (
    "Shared encoder + paired training projector + complete loss (invariance + anti-collapse) — "
    "no EMA, no stop-grad, no decoder"
)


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
    raw_html: bool = False,
) -> str:
    stroke_attr = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    cx = x + w / 2
    cy = y + h / 2 + font_size * 0.35
    body = text if raw_html else escape(text)
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}"{stroke_attr}/>\n'
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
        f'font-size="{font_size}" font-weight="{font_weight}" fill="{text_color}">'
        f"{body}</text>"
    )


def _block(
    x: float,
    y: float,
    w: float,
    h: float,
    title_html: str,
    sub_html: str,
    *,
    fill: str = "#FFFFFF",
    stroke: str = "#94A3B8",
    title_color: str = "#0F172A",
    sub_color: str = "#64748B",
    rx: float = 10,
) -> str:
    cx = x + w / 2
    return (
        f'<g filter="url(#shadow)">'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        f"</g>\n"
        f'<text x="{cx:.1f}" y="{y + h / 2 - 4:.1f}" text-anchor="middle" '
        f'font-size="15" font-weight="700" fill="{title_color}">{title_html}</text>\n'
        f'<text x="{cx:.1f}" y="{y + h / 2 + 15:.1f}" text-anchor="middle" '
        f'font-size="12.5" font-weight="500" fill="{sub_color}">{sub_html}</text>'
    )


def build_svg() -> str:
    w, h = 1440, 584

    # Vertical centers for the two shown parallel branches (View 1 and View V)
    y_top = 186.0
    y_bot = 342.0
    y_mid = (y_top + y_bot) / 2.0  # 264.0

    enc_title = f"Encoder {_sub('f', 'θ')}"
    proj_title = f"Projector {_sub('g', 'φ')}"
    t1_html = f"{_sub('t', '1')}(x)"
    tv_html = f"{_sub('t', 'V')}(x)"
    h1_html = _sub("H", "1")
    hv_html = _sub("H", "V")
    z1_html = _sub("Z", "1")
    zv_html = _sub("Z", "V")
    d_enc_html = f"(B, {_sub('d', 'enc')})"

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
  <text x="56" y="50" font-size="29" font-weight="700" letter-spacing="-0.4" fill="#0F172A">{escape(TITLE)}</text>
  <text x="56" y="78" font-size="15.5" font-weight="400" fill="#475569">{escape(SUBTITLE)}</text>

  <!-- Dashed SSL Loss Harness Container (wraps paired projector + complete loss) -->
  <rect x="668" y="102" width="716" height="332" rx="16"
        fill="#F0FDFA" stroke="#0D9488" stroke-width="1.8" stroke-dasharray="7 5"/>
  {_pill(686, 114, 326, 26, "THIS REPO: PAIRED SSL LOSS HARNESS", "#0F766E", "#FFFFFF", font_size=11.5, font_weight="700", rx=6)}

  <!-- Column 1: Input Batch -->
  {_block(56, y_mid - 42, 114, 84, "Batch x", "B examples", fill="#FFFFFF", stroke="#94A3B8")}

  <!-- Split arrows: Batch x -> Views -->
  <line x1="170" y1="{y_mid:.1f}" x2="222" y2="{y_mid:.1f}" stroke="#475569" stroke-width="2"/>
  <path d="M 222 {y_mid:.1f} Q 232 {y_mid:.1f} 232 {y_mid - 10:.1f} L 232 {y_top + 10:.1f} Q 232 {y_top:.1f} 242 {y_top:.1f} L 254 {y_top:.1f}"
        fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <path d="M 222 {y_mid:.1f} Q 232 {y_mid:.1f} 232 {y_mid + 10:.1f} L 232 {y_bot - 10:.1f} Q 232 {y_bot:.1f} 242 {y_bot:.1f} L 254 {y_bot:.1f}"
        fill="none" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  {_pill(177, y_mid - 12, 46, 24, "V×", "#E2E8F0", "#334155", font_size=11.5, font_weight="700", rx=6)}

  <!-- Column 2: Augmented Views -->
  {_block(260, y_top - 28, 104, 56, "View 1", t1_html, fill="#FFFFFF", stroke="#CBD5E1")}
  <text x="312" y="{y_mid + 6:.1f}" text-anchor="middle" font-size="22" font-weight="700" fill="#94A3B8">⋮</text>
  {_block(260, y_bot - 28, 104, 56, "View V", tv_html, fill="#FFFFFF", stroke="#CBD5E1")}
  <text x="312" y="402" text-anchor="middle" font-size="12" font-style="italic" fill="#64748B">semantic-preserving</text>
  <text x="312" y="418" text-anchor="middle" font-size="12" font-style="italic" fill="#64748B">(crops, paraphrases, …)</text>

  <!-- Arrows: Views -> Encoder -->
  <line x1="364" y1="{y_top:.1f}" x2="404" y2="{y_top:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <line x1="364" y1="{y_bot:.1f}" x2="404" y2="{y_bot:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>

  <!-- Column 3: Shared Encoder f_theta -->
  <line x1="494" y1="{y_top + 34:.1f}" x2="494" y2="{y_bot - 34:.1f}" stroke="#4F46E5" stroke-width="1.8" stroke-dasharray="4 4"/>
  {_block(410, y_top - 34, 168, 68, enc_title, "ViT / BERT / TS", fill="#EEF2FF", stroke="#6366F1", title_color="#1E1B4B", sub_color="#4338CA")}
  {_block(410, y_bot - 34, 168, 68, enc_title, "ViT / BERT / TS", fill="#EEF2FF", stroke="#6366F1", title_color="#1E1B4B", sub_color="#4338CA")}
  {_pill(446, y_mid - 13, 96, 26, "shared θ", "#4F46E5", "#FFFFFF", font_size=12, font_weight="700", rx=6)}

  <!-- Arrows: Encoder -> Projector (carrying H) -->
  <line x1="578" y1="{y_top:.1f}" x2="688" y2="{y_top:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <line x1="578" y1="{y_bot:.1f}" x2="688" y2="{y_bot:.1f}" stroke="#475569" stroke-width="2" marker-end="url(#arrow-slate)"/>
  <text x="624" y="{y_top - 10:.1f}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#334155">{h1_html}</text>
  <text x="624" y="{y_bot - 10:.1f}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#334155">{hv_html}</text>
  <text x="624" y="{y_mid + 4:.1f}" text-anchor="middle" font-size="12" font-weight="500" fill="#64748B">{d_enc_html}</text>

  <!-- Tap off H for downstream evaluation -->
  <circle cx="624" cy="{y_bot:.1f}" r="4" fill="#4F46E5"/>
  <path d="M 624 {y_bot:.1f} L 624 408 Q 624 416 616 416 L 602 416"
        fill="none" stroke="#4F46E5" stroke-width="1.8" marker-end="url(#arrow-indigo)"/>
  {_pill(394, 400, 202, 32, "Keep H for eval (probe / k-NN)", "#FFFFFF", "#3730A3", font_size=12, font_weight="600", rx=8, stroke="#A5B4FC")}

  <!-- Column 4 (inside Harness): Paired Training Projector g_phi -->
  <line x1="788" y1="{y_top + 34:.1f}" x2="788" y2="{y_bot - 34:.1f}" stroke="#0D9488" stroke-width="1.8" stroke-dasharray="4 4"/>
  {_block(694, y_top - 34, 188, 68, proj_title, "design_projector (BN / none)", fill="#FFFFFF", stroke="#0D9488", title_color="#0F172A", sub_color="#0F766E")}
  {_block(694, y_bot - 34, 188, 68, proj_title, "design_projector (BN / none)", fill="#FFFFFF", stroke="#0D9488", title_color="#0F172A", sub_color="#0F766E")}
  {_pill(740, y_mid - 13, 96, 26, "shared φ", "#0D9488", "#FFFFFF", font_size=12, font_weight="700", rx=6)}
  <text x="788" y="408" text-anchor="middle" font-size="12" font-style="italic" fill="#0F766E">discarded after training</text>

  <!-- Merge arrows: Projector -> Loss (carrying Z: (V, B, D)) -->
  <path d="M 882 {y_top:.1f} L 906 {y_top:.1f} Q 914 {y_top:.1f} 914 {y_top + 10:.1f} L 914 {y_mid - 10:.1f} Q 914 {y_mid:.1f} 924 {y_mid:.1f} L 1002 {y_mid:.1f}"
        fill="none" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arrow-teal)"/>
  <path d="M 882 {y_bot:.1f} L 906 {y_bot:.1f} Q 914 {y_bot:.1f} 914 {y_bot - 10:.1f} L 914 {y_mid + 10:.1f} Q 914 {y_mid:.1f} 924 {y_mid:.1f}"
        fill="none" stroke="#0D9488" stroke-width="2.2"/>
  <text x="898" y="{y_top - 10:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0F766E">{z1_html}</text>
  <text x="898" y="{y_bot - 10:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0F766E">{zv_html}</text>
  {_pill(922, y_mid - 13, 72, 26, "(V, B, D)", "#CCFBF1", "#0F766E", font_size=11.5, font_weight="700", rx=6, stroke="#5EEAD4")}

  <!-- Column 5 (inside Harness): Complete Multi-View SSL Loss -->
  <g filter="url(#shadow-strong)">
    <rect x="1010" y="150" width="354" height="236" rx="14" fill="#FFFFFF" stroke="#0D9488" stroke-width="2"/>
  </g>
  <rect x="1010" y="150" width="354" height="38" rx="14" fill="#0D9488"/>
  <rect x="1010" y="174" width="354" height="14" fill="#0D9488"/>
  <text x="1187" y="175" text-anchor="middle" font-size="14.5" font-weight="700" fill="#FFFFFF">Complete Multi-View Loss L(Z)</text>

  <!-- Inner breakdown: Invariance + Anti-Collapse -->
  <rect x="1028" y="202" width="318" height="44" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="1042" y="220" font-size="13" font-weight="700" fill="#0F172A">1. View Invariance</text>
  <text x="1042" y="237" font-size="12" fill="#475569">Pull same-object views {z1_html}…{zv_html} together</text>

  <text x="1187" y="261" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F766E">+  coupled or unified in one callable  +</text>

  <rect x="1028" y="270" width="318" height="44" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>
  <text x="1042" y="288" font-size="13" font-weight="700" fill="#0F172A">2. Explicit Anti-Collapse</text>
  <text x="1042" y="305" font-size="12" fill="#475569">Block zero-norm &amp; low-rank collapse across batch B</text>

  <text x="1187" y="335" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">MMSE-LW · Log-Det SNR · CC-PR · Shared Gauss. · InfoNCE</text>
  <text x="1187" y="352" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">Sph. log-SWD / log-SIGReg · Ang. Log-MMD · SIGReg · VISReg</text>
  <text x="1187" y="374" text-anchor="middle" font-size="11.5" font-style="italic" fill="#0F766E">criterion(views)  →  scalar fp32 loss</text>

  <!-- Bottom Scope Comparison Strip -->
  <g filter="url(#shadow)">
    <rect x="56" y="458" width="648" height="96" rx="12" fill="#FFFFFF" stroke="#5EEAD4" stroke-width="1.5"/>
  </g>
  {_pill(74, 472, 232, 24, "IN SCOPE · SYMMETRIC MULTI-VIEW", "#0D9488", "#FFFFFF", font_size=11.5, font_weight="700", rx=6)}
  <text x="74" y="516" font-size="13.5" font-weight="500" fill="#1E293B">Shared encoder {_sub('f', 'θ')} + paired projector {_sub('g', 'φ')} + complete loss L(Z).</text>
  <text x="74" y="537" font-size="13" fill="#475569">Loss alone prevents collapse — no EMA teacher, no stop-grad, no pixel/token decoder.</text>

  <g filter="url(#shadow)">
    <rect x="736" y="458" width="648" height="96" rx="12" fill="#FFFBEB" stroke="#F59E0B" stroke-width="1.5"/>
  </g>
  {_pill(754, 472, 248, 24, "OUT OF SCOPE · OTHER SSL FAMILIES", "#D97706", "#FFFFFF", font_size=11.5, font_weight="700", rx=6)}
  <text x="754" y="516" font-size="13.5" font-weight="500" fill="#1E293B">Asymmetric EMA / stop-grad / predictor: BYOL, DINO, I-JEPA, V-JEPA, LeWorldModel.</text>
  <text x="754" y="537" font-size="13" fill="#64748B">Reconstruction / generative objectives: MAE, masked LM, autoregressive forecasting.</text>
</svg>
"""


def main() -> None:
    SVG_PATH.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote {SVG_PATH}")


if __name__ == "__main__":
    main()

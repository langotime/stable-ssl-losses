"""Check Markdown files for disallowed GitHub MathJax macros and broken local links/anchors."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

DISALLOWED_MACRO_RE = re.compile(
    r"\\(?:(?:operatorname|DeclareMathOperator)(?:\*|\b)|(?:newcommand|renewcommand|def)\b)"
)
FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
INLINE_CODE_RE = re.compile(r"(`+)([^`]*?)\1")
HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
HTML_HREF_RE = re.compile(r"""href=["']([^"']+)["']""")
HTML_ID_RE = re.compile(r"""\b(?:id|name)=["']([^"']+)["']""")
STRIP_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
STRIP_HTML_TAG_RE = re.compile(r"<[^>]+>")

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        ".claude",
        ".codex",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
        "build",
        "dist",
        "lean",
    }
)


def _iter_scannable_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield (lineno, text) outside non-math fenced code blocks and inline code."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_is_math = False

    for lineno, line in enumerate(text.splitlines(), 1):
        if not in_fence:
            m_open = FENCE_OPEN_RE.match(line)
            if m_open:
                in_fence = True
                fence_char = m_open.group(1)[0]
                fence_len = len(m_open.group(1))
                info = m_open.group(2).strip().split()
                fence_is_math = bool(info) and info[0].lower() == "math"
                continue
            yield lineno, INLINE_CODE_RE.sub("", line)
            continue

        if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
            in_fence = False
            fence_is_math = False
            continue
        if fence_is_math:
            yield lineno, line


def find_disallowed_math_macros(text: str) -> list[tuple[int, str]]:
    """Return (lineno, macro) hits for disallowed GitHub MathJax macros."""
    hits: list[tuple[int, str]] = []
    for lineno, scannable in _iter_scannable_lines(text):
        for match in DISALLOWED_MACRO_RE.finditer(scannable):
            hits.append((lineno, match.group(0)))
    return hits


def scan_repo_markdown(root: Path = ROOT) -> list[str]:
    """Scan all Markdown files under root and return formatted error strings."""
    errors: list[str] = []
    for md_path in sorted(root.rglob("*.md")):
        rel_parts = md_path.relative_to(root).parts
        if any(p in IGNORED_DIRS or p.endswith(".egg-info") for p in rel_parts):
            continue
        text = md_path.read_text(encoding="utf-8")
        for lineno, macro in find_disallowed_math_macros(text):
            rel = md_path.relative_to(root)
            errors.append(
                f"{rel}:{lineno}: disallowed GitHub MathJax macro {macro!r} "
                "(use \\mathrm{...} or a built-in operator)"
            )
    return errors


def _github_slug(heading: str) -> str:
    """Compute a GitHub-style heading anchor slug."""
    text = STRIP_MD_LINK_RE.sub(r"\1", heading)
    text = STRIP_HTML_TAG_RE.sub("", text)
    text = text.replace("`", "").strip().lower()
    # Keep word chars (including unicode letters/digits), spaces, and hyphens
    cleaned = "".join(ch for ch in text if ch.isalnum() or ch in (" ", "-", "_"))
    return cleaned.replace(" ", "-")


def _collect_anchors(text: str) -> set[str]:
    """Collect GitHub heading slugs and explicit HTML id/name anchors in a Markdown file."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        if not in_fence:
            m_open = FENCE_OPEN_RE.match(line)
            if m_open:
                in_fence = True
                fence_char = m_open.group(1)[0]
                fence_len = len(m_open.group(1))
                continue
        else:
            if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                in_fence = False
            continue

        for m_id in HTML_ID_RE.finditer(line):
            anchors.add(m_id.group(1).strip().lower())

        m_head = HEADING_RE.match(line)
        if m_head:
            base = _github_slug(m_head.group(1))
            if not base:
                continue
            seen = counts.get(base, 0)
            counts[base] = seen + 1
            anchors.add(base if seen == 0 else f"{base}-{seen}")
    return anchors


def scan_repo_links(root: Path = ROOT) -> list[str]:
    """Verify local relative Markdown links and anchors across repo Markdown files."""
    errors: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}

    def get_anchors(path: Path) -> set[str]:
        if path not in anchor_cache:
            anchor_cache[path] = _collect_anchors(path.read_text(encoding="utf-8"))
        return anchor_cache[path]

    for md_path in sorted(root.rglob("*.md")):
        rel_parts = md_path.relative_to(root).parts
        if any(p in IGNORED_DIRS or p.endswith(".egg-info") for p in rel_parts):
            continue
        text = md_path.read_text(encoding="utf-8")
        rel = md_path.relative_to(root)

        for lineno, scannable in _iter_scannable_lines(text):
            targets = [m.group(1) for m in MD_LINK_RE.finditer(scannable)]
            targets.extend(m.group(1) for m in HTML_HREF_RE.finditer(scannable))
            for raw_target in targets:
                target = unquote(raw_target.strip())
                if not target or target.startswith(("http://", "https://", "mailto:", "tel:")):
                    continue
                if target.startswith("#"):
                    dest = md_path
                    frag = target[1:]
                else:
                    path_part, _, frag = target.partition("#")
                    dest = (md_path.parent / path_part).resolve()
                    try:
                        dest.relative_to(root.resolve())
                    except ValueError:
                        errors.append(f"{rel}:{lineno}: relative link escapes repo root: {raw_target!r}")
                        continue
                    if not dest.exists():
                        errors.append(f"{rel}:{lineno}: broken relative link {raw_target!r}")
                        continue
                    if dest.is_dir():
                        readme_cand = dest / "README.md"
                        if frag and readme_cand.is_file():
                            dest = readme_cand
                        else:
                            continue
                if frag and dest.suffix.lower() == ".md":
                    frag_norm = frag.lower()
                    if frag_norm not in get_anchors(dest):
                        errors.append(
                            f"{rel}:{lineno}: broken anchor #{frag} in {dest.relative_to(root)}"
                        )
    return errors


def test_scanner_behavior() -> None:
    sample = (
        "Inline code `\\operatorname{tr}` and ``\\def\\x{1}`` are allowed.\n"
        "```python\n"
        "s = r'\\operatorname{tr}'\n"
        "```\n"
        "$$\\mathrm{tr}(A)$$\n"
    )
    assert find_disallowed_math_macros(sample) == []

    bad = (
        "Formula $\\operatorname{tr}(A)$.\n"
        "```math\n"
        "\\operatorname*{arg\\,max}_x f(x)\n"
        "```\n"
        "$$\\newcommand{\\foo}{x}$$\n"
    )
    assert find_disallowed_math_macros(bad) == [
        (1, "\\operatorname"),
        (3, "\\operatorname*"),
        (5, "\\newcommand"),
    ]


def test_no_disallowed_github_math_macros() -> None:
    errors = scan_repo_markdown(ROOT)
    assert not errors, "Disallowed GitHub MathJax macros found:\n" + "\n".join(errors)


def test_no_broken_local_markdown_links() -> None:
    errors = scan_repo_links(ROOT)
    assert not errors, "Broken local Markdown links/anchors found:\n" + "\n".join(errors)


if __name__ == "__main__":
    test_scanner_behavior()
    repo_errors = scan_repo_markdown(ROOT) + scan_repo_links(ROOT)
    if repo_errors:
        print("Docs check FAILED:", file=sys.stderr)
        for err in repo_errors:
            print(f"  - {err}", file=sys.stderr)
        raise SystemExit(1)
    print("Docs check PASSED.")

"""Check Markdown files for LaTeX macros disallowed by GitHub MathJax."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DISALLOWED_MACRO_RE = re.compile(
    r"\\(?:(?:operatorname|DeclareMathOperator)(?:\*|\b)|(?:newcommand|renewcommand|def)\b)"
)
FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
INLINE_CODE_RE = re.compile(r"(`+)([^`]*?)\1")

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


if __name__ == "__main__":
    test_scanner_behavior()
    repo_errors = scan_repo_markdown(ROOT)
    if repo_errors:
        print("Docs math check FAILED:", file=sys.stderr)
        for err in repo_errors:
            print(f"  - {err}", file=sys.stderr)
        raise SystemExit(1)
    print("Docs math check PASSED.")

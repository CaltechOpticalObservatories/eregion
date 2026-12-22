"""
Report logic that a skill script and the harness each define separately.

The harness was extracted from `.claude/skills/run-eregion-ptc/driver.py` and the
extraction was left half done: the data-generation half moved here while the analysis half
was re-derived here and kept there too. Nothing was copy-pasted, so "no copied code" never
applied, and every test passed, because two copies of correct code behave identically.
Only a check on the finished state catches that.

Compares normalised code lines, not names: a renamed constant (`PTC_KEYS` for
`SUMMARY_COLUMNS`) or an inlined call chain carries the same lines and is caught, where a
name-collision check saw one of the four duplications that were there.

Two rules keep it from crying wolf, each measured against the duplication it was built for:

- **Import lines do not count.** Two files importing `PTC` both use it; that is not logic
  written twice. Dropping imports left all three substantive findings in the known case.
- **`IGNORED` holds scaffolding** that any script of this shape carries. Keep it short:
  every entry is a line the check can no longer see.

Run from the repository root:

    python -m tests.synthetic.duplication            # report, exit non-zero on a hit
    python -m tests.synthetic.duplication -v         # also list the clean pairs
"""
from __future__ import annotations

import argparse
import ast
import io
import itertools
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / ".claude" / "skills"
HARNESS = ROOT / "tests" / "synthetic"

MIN_LENGTH = 25  # shorter lines repeat across unrelated files without meaning anything

IGNORED = (
    # Finding the repo root is what lets a skill script import this package at all, so it
    # cannot itself be imported from here.
    "REPO_ROOT = Path(__file__).resolve().parents[3]",
    "if str(REPO_ROOT) not in sys.path:",
    "sys.path.insert(0, str(REPO_ROOT))",
    # argparse scaffolding, identical in every script that takes a subcommand.
    "def main(argv=None) -> int:",
    "p = argparse.ArgumentParser(description=__doc__,",
    "formatter_class=argparse.RawDescriptionHelpFormatter)",
    'if __name__ == "__main__":',
    # Single stdlib calls, carrying no logic of ours.
    "logging.disable(logging.INFO)",
    "out.mkdir(parents=True, exist_ok=True)",
)


def code_lines(path: Path) -> dict[str, int]:
    """
    Read a file as normalised code lines, without comments, docstrings, blanks or imports.

    :param path: Python file to read.
    :return: Mapping of a stripped code line to the first line number it appears on.
    :raises SyntaxError: If the file does not parse.
    """
    source = path.read_text()
    lines = source.splitlines()

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            row, col = token.start
            lines[row - 1] = lines[row - 1][:col]

    skip: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        first = node.body[0] if node.body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            skip.update(range(first.lineno, first.end_lineno + 1))

    found: dict[str, int] = {}
    for number, text in enumerate(lines, start=1):
        line = text.strip()
        if number in skip or len(line) <= MIN_LENGTH or line in IGNORED:
            continue
        if line.startswith(("import ", "from ")):
            continue
        found.setdefault(line, number)
    return found


def shared(left: Path, right: Path) -> list[tuple[str, int, int]]:
    """
    Find code lines that both files define.

    :param left: First file.
    :param right: Second file.
    :return: Triples of the shared line and its line number in each file, in left's order.
    """
    a, b = code_lines(left), code_lines(right)
    return sorted(((line, a[line], b[line]) for line in a.keys() & b.keys()), key=lambda t: t[1])


def pairs() -> list[tuple[Path, Path]]:
    """
    The file pairs to compare: every skill script against every other skill script and
    against every harness module. Harness modules are not compared with each other, where
    sharing a line is how one package is meant to read.

    :return: List of (left, right) pairs.
    """
    scripts = sorted(p for p in SKILLS.glob("*/*.py") if not p.name.startswith("_"))
    modules = sorted(p for p in HARNESS.glob("*.py") if p.name != Path(__file__).name)
    return list(itertools.combinations(scripts, 2)) + [(s, m) for s in scripts for m in modules]


def report(verbose: bool = False) -> int:
    """
    Compare every pair and print what they share.

    :param verbose: Also print the pairs that share nothing.
    :return: Number of shared code lines found.
    """
    hits = 0
    for left, right in pairs():
        found = shared(left, right)
        if not found:
            if verbose:
                print(f"  ok   {left.relative_to(ROOT)} | {right.relative_to(ROOT)}")
            continue
        hits += len(found)
        print(f"\n{left.relative_to(ROOT)} and {right.relative_to(ROOT)} both define "
              f"{len(found)} code line(s):")
        for line, a, b in found:
            print(f"  :{a} | :{b}  {line}")
    return hits


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true", help="list the clean pairs too")
    args = p.parse_args(argv)

    hits = report(args.verbose)
    print(f"\n{len(pairs())} pair(s) compared, {hits} shared code line(s).")
    if hits:
        print("Move the shared code into tests/synthetic/ and import it. If a line really is "
              "scaffolding, add it to IGNORED in this file with the reason.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

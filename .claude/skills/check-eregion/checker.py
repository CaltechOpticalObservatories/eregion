#!/usr/bin/env python
"""
eregion regression checker: did this refactor move the API, the maths, or both?

Agent tooling, not product code. Nothing it writes lands in the repo.

  python checker.py geometry     slicing, regions, readout order, focal-plane assembly
  python checker.py invariants   physics that must survive any refactor, with numbers
  python checker.py api          public surface against tests/baseline/eregion_api.json
  python checker.py all          all three

Add -v to see eregion's per-image INFO logging, which is off by default.

The pass/fail verdicts come from the repo's own tests, so there is one definition of each
check; this only groups them and adds the measured values that make a failure diagnosable.
Reading the result:

  API clean, invariants failing -> the maths moved under a stable surface
  API dirty, invariants clean   -> a rename or signature change, behaviour intact
  both dirty                    -> a redesign; re-cut the baseline once it is intentional
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASELINE = REPO_ROOT / "tests" / "baseline" / "eregion_api.json"

GROUPS = {
    "geometry": ["tests/test_geometry_slicing.py", "tests/test_focalplane_assembly.py"],
    "invariants": ["tests/test_invariants.py"],
    "api": ["tests/test_api_surface.py"],
}


# ---------------------------------------------------------------- reporting

class Report:
    """Collects rows, prints one aligned table, and decides the exit code."""

    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []
        self.notes: list[str] = []

    def add(self, ok: bool, name: str, measured: str) -> None:
        """
        :param ok: whether the check passed.
        :param name: short check name.
        :param measured: the value or count behind the verdict.
        """
        self.rows.append((ok, name, measured))

    def note(self, text: str) -> None:
        """:param text: detail printed under the table, for failures."""
        self.notes.append(text)

    def render(self) -> int:
        """:return: 0 if every row passed, 1 otherwise."""
        if not self.rows:
            print("no checks ran")
            return 1
        width = max(len(n) for _, n, _ in self.rows)
        print()
        for ok, name, measured in self.rows:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  {measured}")
        for text in self.notes:
            print(f"\n{text}")
        failed = [n for ok, n, _ in self.rows if not ok]
        print(f"\n[checker] {len(self.rows) - len(failed)}/{len(self.rows)} passed"
              + (f", failed: {', '.join(failed)}" if failed else ""))
        return 1 if failed else 0


# ---------------------------------------------------------------- pytest delegation

def run_tests(paths: list[str]) -> tuple[bool, str, str]:
    """
    Run part of the suite and summarise it.

    :param paths: test file paths, relative to the repo root.
    :return: (passed, one-line count, failure detail or '').
    """
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *paths, "-q", "--no-header",
         "-p", "no:cacheprovider", "--tb=line"],
        cwd=REPO_ROOT, capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    summary = next((ln for ln in reversed(lines) if "passed" in ln or "failed" in ln
                    or "error" in ln), "no pytest summary")
    if proc.returncode == 0:
        return True, summary.strip(), ""
    detail = [ln for ln in lines if ln.startswith("E ") or "assert" in ln.lower()
              or ln.startswith("FAILED") or ln.startswith("ERROR")]
    return False, summary.strip(), "\n".join(f"    {ln}" for ln in detail[:25])


# ---------------------------------------------------------------- measurements

def measure(report: Report) -> None:
    """
    Run one PTC chain over synthetic noise frames and print what it recovered. These are
    the numbers a failing invariant is about, so having them on a passing run too shows
    how much headroom each tolerance has.

    :param report: report to add rows to.
    """
    from tests.synthetic import build as B, detector as D, frames as F, pipeline as P

    with tempfile.TemporaryDirectory(prefix="eregion-check-") as tmp:
        build = D.two_channel()
        info = B.build_dataset(Path(tmp), build, pattern="noise")
        chain = P.ptc_chain(B.load_images(build, info["raw"]))

    table = chain["table"]
    gains = P.recovered_gain(table)
    report.add(all(abs(g - F.GAIN) <= 0.25 for g in gains),
               "gain recovery",
               f"{', '.join(f'{k}={v:.3f}' for k, v in gains.items())} e-/ADU "
               f"(injected {F.GAIN}, tol 0.25)")

    fits = P.ptc_linearity(table)
    report.add(all(f["r_squared"] > 0.999 for f in fits.values()),
               "ptc linearity",
               ", ".join(f"{k}: R2={v['r_squared']:.5f} gain={v['gain_from_slope']:.3f}"
                         for k, v in fits.items()) + " (R2 > 0.999)")

    biases = list(chain["biases"])
    noises = {o: P.read_noise_from_pair(biases[0], biases[1], o)
              for o in ("chan_1", "chan_2")}
    report.add(all(abs(n - F.READ_NOISE) <= 0.1 * F.READ_NOISE for n in noises.values()),
               "read noise",
               f"{', '.join(f'{k}={v:.3f}' for k, v in noises.items())} e- "
               f"(injected {F.READ_NOISE}, tol 10%)")

    overscans = [float(out.get_var("data", region="serial_overscan").mean())
                 for im in chain["biases"] for out in im.outputs.values()]
    worst = max(overscans, key=abs)
    report.add(abs(worst) <= 0.5, "overscan subtraction",
               f"worst residual mean {worst:+.4f} ADU over {len(overscans)} outputs "
               f"(tol 0.5)")


# ---------------------------------------------------------------- api

def check_api(report: Report, baseline: Path, show_added: bool) -> None:
    """
    Diff the live public surface against a committed baseline.

    :param report: report to add rows to.
    :param baseline: path to the baseline JSON.
    :param show_added: whether to list additions, which never fail the check.
    """
    from tests.synthetic import api_snapshot as A

    if not baseline.exists():
        report.add(False, "api baseline", f"missing: {baseline}")
        report.note(f"    write one with: python -m tests.synthetic.api_snapshot "
                    f"--write {baseline.relative_to(REPO_ROOT)}")
        return

    old, new = A.load(baseline), A.snapshot()
    result = A.diff(old, new)
    broke = result["removed"] or result["changed"]
    report.add(not broke, "api surface",
               f"{len(result['removed'])} removed, {len(result['changed'])} changed, "
               f"{len(result['added'])} added "
               f"(baseline {old.get('version', '?')})")
    if broke or (show_added and result["added"]):
        report.note(A.format_diff(result, show_added=show_added))


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["geometry", "invariants", "api", "all"])
    p.add_argument("--baseline", default=str(BASELINE),
                   help="API baseline JSON to diff against")
    p.add_argument("--show-added", action="store_true",
                   help="list API additions too; they never fail the check")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show eregion's per-image INFO logging, off by default so the "
                        "table stays readable")
    args = p.parse_args(argv)

    if not args.verbose:
        # configure_logger() pins each named logger to INFO with propagate=False, so
        # raising a root level does nothing; disable() cuts in at emit time regardless.
        logging.disable(logging.INFO)

    report = Report()
    wanted = list(GROUPS) if args.command == "all" else [args.command]
    print(f"[checker] repo = {REPO_ROOT}")

    for group in wanted:
        print(f"[checker] running {group} tests ...")
        ok, summary, detail = run_tests(GROUPS[group])
        report.add(ok, f"{group} tests", summary)
        if detail:
            report.note(f"  {group}:\n{detail}")

    if args.command in ("invariants", "all"):
        print("[checker] measuring the ptc chain ...")
        measure(report)
    if args.command in ("api", "all"):
        check_api(report, Path(args.baseline), args.show_added)

    return report.render()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)

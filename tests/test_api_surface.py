"""
The public API against its committed baseline.

Removals and signature changes fail; additions do not. That asymmetry is deliberate: during
a refactor new names arrive constantly, and if they failed too the reflex would be to
regenerate the baseline, which is exactly how a real removal slips through.

Regenerate after an intentional change:

    python -m tests.synthetic.api_snapshot --write tests/baseline/eregion_api.json
"""
from __future__ import annotations

import pytest

from tests.synthetic import api_snapshot as A


@pytest.fixture(scope="module")
def report():
    if not A.DEFAULT_BASELINE.exists():
        pytest.skip(f"no baseline at {A.DEFAULT_BASELINE}; write one with --write")
    return A.diff(A.load(A.DEFAULT_BASELINE), A.snapshot())


def test_no_public_api_was_removed(report):
    assert not report["removed"], (
        "public names the baseline has and this tree does not:\n"
        + "\n".join(f"  {path}  (was {was})" for path, was in report["removed"].items())
        + "\nIf the removal is intended, regenerate the baseline."
    )


def test_no_public_signature_changed(report):
    assert not report["changed"], (
        "public signatures that differ from the baseline:\n"
        + "\n".join(f"  {path}\n      was {was}\n      now {now}"
                    for path, (was, now) in report["changed"].items())
        + "\nIf the change is intended, regenerate the baseline."
    )


def test_snapshot_is_stable_between_runs():
    # Default values often render via object.__repr__, which embeds an instance address
    # that moves every run. If that leaks into the snapshot the baseline reports phantom
    # changes forever, so pin the scrubbing here rather than discovering it in CI.
    first, second = A.snapshot(), A.snapshot()
    drift = A.diff(first, second)
    assert not drift["changed"] and not drift["removed"] and not drift["added"], (
        "two snapshots of one interpreter differ:\n" + A.format_diff(drift)
    )


def test_every_module_still_imports():
    snap = A.snapshot()
    broken = {name: mod["error"] for name, mod in snap["modules"].items() if mod["error"]}
    assert not broken, f"modules that no longer import: {broken}"

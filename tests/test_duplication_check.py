"""
Tests for the duplication check: that the repository is clean, and that the check bites.
"""
from pathlib import Path

from tests.synthetic.duplication import pairs, shared


def write(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body)
    return path


def test_no_skill_script_duplicates_the_harness():
    offenders = {f"{left.name} | {right.name}": shared(left, right)
                 for left, right in pairs() if shared(left, right)}
    assert not offenders, offenders


def test_shared_logic_is_reported(tmp_path):
    line = 'view["gain_e_per_adu"] = view["mean"] / view["variance"]'
    left = write(tmp_path, "left.py", f'"""Doc."""\nimport pandas as pd\n\n\ndef a(view):\n    {line}\n')
    right = write(tmp_path, "right.py", f'"""Doc."""\nimport numpy as np\n\n\ndef b(view):\n    {line}\n')
    assert [hit[0] for hit in shared(left, right)] == [line]


def test_imports_and_scaffolding_are_not_reported(tmp_path):
    # Both files import the same task and carry the same argparse scaffolding. Neither is
    # logic written twice, and flagging either would make the check unusable.
    body = ('"""Doc."""\n'
            'import argparse\n'
            'from eregion.tasks.ptc import PTC\n'
            'from eregion.tasks.calibration import MasterBias\n\n\n'
            'def main(argv=None) -> int:\n'
            '    p = argparse.ArgumentParser(description=__doc__,\n'
            '                                formatter_class=argparse.RawDescriptionHelpFormatter)\n'
            '    return 0\n\n\n'
            'if __name__ == "__main__":\n'
            '    raise SystemExit(main())\n')
    assert shared(write(tmp_path, "l.py", body), write(tmp_path, "r.py", body)) == []


def test_comments_and_docstrings_are_not_reported(tmp_path):
    body = ('"""A module docstring long enough to pass the length filter."""\n\n\n'
            'def f():\n'
            '    """A function docstring long enough to pass the length filter."""\n'
            '    # A comment long enough to pass the length filter too.\n'
            '    return 1\n')
    assert shared(write(tmp_path, "l.py", body), write(tmp_path, "r.py", body)) == []

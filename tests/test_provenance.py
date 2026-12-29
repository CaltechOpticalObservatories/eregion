import json
import platform
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import eregion
from eregion.io.fits_artifact import FITSArtifact
from eregion.io.provenance import (
    SoftwareState,
    add_provenance,
    git_state,
    software_state,
)


def _git(repo, *args, **kwargs):
    config = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    config += ["-c", "commit.gpgsign=false"]
    command = ["git", "-C", str(repo), *config, *args]
    return subprocess.run(command, check=True, capture_output=True, **kwargs).stdout


@pytest.fixture
def repo(tmp_path):
    """A git repository with one commit."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init")
    (path / "code.py").write_text("x = 1\n")
    (path / ".gitignore").write_text("venv/\n")
    _git(path, "add", ".")
    _git(path, "commit", "-m", "first")
    return path


def test_state_without_changes(repo):
    state = git_state(repo)
    assert state.commit == _git(repo, "rev-parse", "HEAD").decode().strip()
    assert state.status == ""
    assert state.diff == b""


def test_state_includes_uncommitted_changes(repo):
    (repo / "code.py").write_text("x = 2\n")
    (repo / "new.py").write_text("y = 1\n")
    state = git_state(repo)
    assert state.status.splitlines() == [" M code.py", "?? new.py"]
    assert b"+x = 2" in state.diff
    assert b"y = 1" not in state.diff  # git only has the names of untracked files


def test_no_state_outside_a_repository(tmp_path):
    with warnings.catch_warnings(action="error"):
        assert git_state(tmp_path) is None


def test_warns_if_git_fails(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    with pytest.warns(UserWarning, match="could not get the git state"):
        assert git_state(tmp_path) is None  # there is no commit yet


def test_no_state_for_a_package_installed_inside_another_repository(repo):
    package = repo / "venv" / "package"
    package.mkdir(parents=True)
    (package / "code.py").write_text("z = 1\n")
    assert git_state(package) is None


def test_state_of_a_package():
    state = software_state("eregion")
    assert state.name == "eregion"
    assert state.version == eregion.__version__
    assert state.git == git_state(Path(eregion.__file__).parent)
    assert state.environment["python"] == platform.python_version()
    assert state.environment["packages"]["numpy"] == np.__version__


def test_state_of_scripts_which_are_not_a_package(repo):
    state = software_state("my analysis", directory=repo)
    assert state.name == "my analysis"
    assert state.version == "unknown"
    assert state.git.commit == _git(repo, "rev-parse", "HEAD").decode().strip()


def test_warns_if_scripts_are_not_in_git(tmp_path):
    with pytest.warns(UserWarning, match="no git commit found for 'my analysis'"):
        assert software_state("my analysis", directory=tmp_path).git is None


def test_environment_has_the_source_of_a_package_installed_from_git(
    tmp_path, monkeypatch
):
    info = tmp_path / "mypackage-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: mypackage\nVersion: 1.0\n")
    source = {
        "url": "https://example.com/mypackage.git",
        "vcs_info": {"vcs": "git", "commit_id": "abc123"},
    }
    (info / "direct_url.json").write_text(json.dumps(source))
    monkeypatch.syspath_prepend(tmp_path)
    environment = software_state("eregion").environment
    assert environment["packages"]["mypackage"] == "1.0"
    assert environment["direct_urls"]["mypackage"] == source
    assert "numpy" not in environment["direct_urls"]


def _read_record(artifact, name):
    return json.loads(artifact[name].as_array().tobytes())


def test_record_is_enough_to_get_the_code_back(repo, tmp_path):
    (repo / "code.py").write_text("x = 2\n")
    environment = software_state("eregion").environment
    artifact = FITSArtifact.make_empty()
    add_provenance(
        artifact, SoftwareState("mycode", "1.0", git_state(repo), environment)
    )
    artifact.save(tmp_path / "a.fits")

    loaded = FITSArtifact.load(tmp_path / "a.fits")
    record = _read_record(loaded, "provenance/1")
    assert record["STATUS"] == " M code.py\n"
    assert record["ENVIRONMENT"] == environment
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", str(repo), str(clone))
    _git(clone, "checkout", record["COMMIT"])
    _git(clone, "apply", "-", input=loaded["provenance/1/diff"].as_array().tobytes())
    assert (clone / "code.py").read_text() == "x = 2\n"


def test_record_is_readable_in_the_primary_header(repo, tmp_path):
    artifact = FITSArtifact.make_empty()
    state = git_state(repo)
    add_provenance(artifact, SoftwareState("mycode", "1.0", state, {}))
    artifact.save(tmp_path / "a.fits")
    header = fits.getheader(tmp_path / "a.fits")
    assert header["SOFTWARE"] == "mycode"
    assert header["SOFTVERS"] == "1.0"
    assert header["COMMIT"] == state.commit
    assert header["MODIFIED"] is False
    assert "provenance/1/diff" not in artifact


def test_earlier_records_are_kept(repo, tmp_path):
    artifact = FITSArtifact.make_empty()
    add_provenance(artifact, SoftwareState("first", "1.0", git_state(repo), {}))
    artifact.save(tmp_path / "a.fits")

    loaded = FITSArtifact.load(tmp_path / "a.fits")
    add_provenance(loaded, SoftwareState("second", "2.0", None, {}))
    loaded.save(tmp_path / "b.fits")

    final = FITSArtifact.load(tmp_path / "b.fits")
    assert _read_record(final, "provenance/1")["SOFTWARE"] == "first"
    assert _read_record(final, "provenance/2")["SOFTWARE"] == "second"
    assert final.toplevel_metadata["SOFTWARE"] == "second"
    assert "COMMIT" not in final.toplevel_metadata  # the second has no git state

import subprocess
import warnings

import pytest

from eregion.io.provenance import git_state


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

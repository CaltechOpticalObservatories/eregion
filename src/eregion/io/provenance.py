"""
Find out which version of some software is running, including changes not yet committed to git.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitState:
    """The state of a git repository."""

    commit: str
    status: str  # one line for each changed or untracked file, empty if there are none
    diff: bytes  # changes to tracked files since the commit, which `git apply` can read


def git_state(directory: Path | str) -> GitState | None:
    """
    Get the state of the whole git repository which `directory` is part of. None if git
    doesn't track anything in the directory (e.g. an installed package), or can't be run,
    with a warning if that is because git failed.

    Python goes on running the code it imported even if the files change, so call this early, once.
    """


    # Implementation note: I considered (and am still considering) using pygit2 here instead of these
    # hand written git commands. That's how I did it in my previous implementation in opmd-dh package.
    # However, I think in this case the surface of git we need is limited enough to do it by hand, and
    # given the infrequency of updates, unlikely to be too fragile. If we decide we need more stuff in
    # future, we should consider switching. Pygit2 wouldn't depend on an external system git, and has a
    # nicer interface. On the downside, it is a compiled extension, and anyone wanting this provenance
    # information for non-installed packages almost certainly got them from git therefore almost
    # certainly has a git installed. The question really is, "is that git on the path for a Windows user?",
    # which may well be a pain point.

    def git(*args: str) -> bytes:
        command = ["git", "-C", str(directory), *args]
        env = os.environ | {"LC_ALL": "C"}  # so that error messages are in English
        return subprocess.run(command, capture_output=True, check=True, env=env).stdout

    try:
        # a virtual environment is often inside the repository of some other project
        if not git("ls-files"):
            return None
        return GitState(
            commit=git("rev-parse", "HEAD").decode().strip(),
            status=git("status", "--porcelain").decode(),
            diff=git("diff", "--binary", "--no-ext-diff", "--no-color", "HEAD"),
        )
    except OSError as error:  # e.g. git is not installed
        reason = str(error)
    except subprocess.CalledProcessError as error:
        reason = error.stderr.decode().strip()
        if "not a git repository (or any" in reason:
            return None
    warnings.warn(f"could not get the git state of {directory}: {reason}", stacklevel=2)
    return None

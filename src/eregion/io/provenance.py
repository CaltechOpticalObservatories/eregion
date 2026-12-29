"""
Find out which version of some software is running, including changes not yet committed to git.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import warnings
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GitState:
    """The state of a git repository."""

    commit: str
    status: str  # one line for each changed or untracked file, empty if there are none
    diff: bytes  # changes to tracked files since the commit, which `git apply` can read


@dataclass(frozen=True)
class SoftwareState:
    """Which version of some software is running, and what it is running on."""

    name: str
    version: str
    git: GitState | None
    environment: dict[str, Any]  # python, operating system and installed packages


def software_state(name: str, directory: Path | str | None = None) -> SoftwareState:
    """
    Get the version and git state of an importable package, e.g. "eregion", and its environment.

    For scripts which are not a package, give the directory they are in. Nothing is imported then,
    `name` can be anything, and the version is "unknown".

    Python goes on running the code it imported even if the files change, so call this once, at the
    start of a script.
    """
    if directory is None:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        git = git_state(Path(module.__file__).parent)
    else:
        version = "unknown"
        git = git_state(directory)
        # normal for an installed package, but without git these scripts can't be identified
        if git is None:
            warnings.warn(
                f"no git commit found for '{name}' in {directory}", stacklevel=2
            )
    return SoftwareState(
        name=name,
        version=version,
        git=git,
        environment=_environment(),
    )


def _environment() -> dict[str, Any]:
    try:
        system = platform.freedesktop_os_release()["PRETTY_NAME"]
    except OSError:  # not linux
        system = platform.system()
    # if a package is found twice, python imports the first, so that has to be the last one set here
    installed = list(reversed(list(distributions())))
    # where packages not installed from an index came from, with any git commit (PEP 610)
    direct_urls = {
        d.name: json.loads(text)
        for d in installed
        if (text := d.read_text("direct_url.json"))
    }
    return {
        "python": platform.python_version(),
        "system": system,
        "platform": platform.platform(),  # includes the kernel, processor type and libc
        "packages": {d.name: d.version for d in installed},
        "direct_urls": direct_urls,
    }


def git_state(directory: Path | str) -> GitState | None:
    """
    Get the state of the whole git repository which `directory` is part of. None if git
    doesn't track anything in the directory (e.g. an installed package), or can't be run,
    with a warning if that is because git failed.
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

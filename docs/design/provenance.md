---
orphan: true
---

# Recording which software wrote a file

Status: `eregion/io/provenance.py` is implemented. It is called by hand from a run script for
now; eregion does not call it by itself. This branch is stacked on the binary container
one (`binary_file_container`).

## 1. Aim

Given a results file, be able to tell exactly which code wrote it, including changes that were
not committed. A commit hash alone is misleading when there were such changes, so the diff from
the last commit is stored as well.

Keep it simple. Users are trusted, so nothing is filtered or removed from what is recorded.

## 2. Findings

- `eregion.__version__` is not enough. setuptools-scm writes it when the package is installed, so
  in an editable install it goes out of date: in one checkout at commit `2387900`, it still named
  `10888cf83`. Git has to be asked directly.
- Asking git is cheap: commit, status and diff together took about 10 ms.
- `git diff HEAD` covers staged and unstaged changes, but not untracked files. `git status --short`
  lists those by name, and also shows whether anything was changed at all.
- Python goes on running the code it imported even if the files are edited later. Git should
  therefore be asked once, early, and not each time a file is saved.
- A package installed normally has no repository. Only its version can be recorded.
- The container needs no changes. Its file-level metadata and byte arrays (already used for the
  xarray description) are enough.

## 3. Plan

What a file holds:

| Where | What |
|---|---|
| File-level metadata (FITS primary header) | software name, version, commit, whether there were uncommitted changes, time written |
| Item `provenance/1` | the same, the output of `git status --porcelain`, the python version, the operating system and the versions of all installed packages (and where they came from, if not from an index such as PyPI), as UTF-8 JSON |
| Item `provenance/1/diff` | the output of `git diff HEAD`, as bytes; only if there is one |

When a file is loaded, added to and saved again, the next record is `provenance/2`, and so on. The
file-level metadata describes the latest. Replacing the record would lose who wrote the original
data.

Code, in two parts, because the container package must not depend on the rest of eregion:

1. `eregion/io/provenance.py`, usable by any project:
   - `git_state(directory)` returns the commit, status and diff of the repository holding
     `directory`, or `None` if git does not track anything in it or is not available. A package in a
     virtual environment is often inside another project's repository, which must not be recorded.
   - `software_state(name)` returns the name, version and git state of a python package, and
     the environment it runs in.
   - `add_provenance(artifact, software)` writes the table above from that.
2. In eregion itself, nothing for now. A run script calls these by hand:

   ```python
   software = software_state("eregion")  # at the start of the script
   ...
   add_provenance(artifact, software)
   artifact.save(path)
   ```

   Other software is recorded in the same way, with one more call of each. For loose scripts, use
   `software_state("my analysis", directory=Path(__file__).parent)`.

Commits:

1. Add `git_state`, tested on a temporary repository: clean, changed, with an untracked file, and
   not a repository.
2. Add `software_state`.
3. Add `add_provenance`, with a test that applying the stored diff to the stored commit gives back
   the changed file.

Later, eregion could record its own state whenever it saves results. Nothing in eregion saves
through the container yet, so that waits for, or comes with, the code that does.

## 4. Open questions

- If eregion does this by itself, is git asked when eregion is imported, or when a flow starts?
  Import is closest to the code that runs, but adds the call to every import, including
  `eregion --help`.
- Flow configs are not covered, unless they are in one of the repositories recorded. `TaskResult.params`
  records task parameters already; is that enough?

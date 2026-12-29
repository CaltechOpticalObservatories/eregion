---
orphan: true
---

# Recording which software wrote a file

Status: notes only, nothing is implemented. This is the plan for the PR after the binary
container one (branch `binary_file_container`), on which this branch is stacked.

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
| Item `provenance` | the same and the output of `git status --short`, as UTF-8 JSON |
| Item `provenance/diff` | the output of `git diff HEAD`, as bytes; only if there is one |

Code, in two parts, because the container package must not depend on the rest of eregion:

1. `eregion/io/provenance.py`, usable by any project:
   - `git_state(path)` returns the commit, status and diff of the repository holding `path`, or
     `None` if there is none or git is not available.
   - `add_provenance(artifact, software, version, git)` writes the table above.
2. In eregion itself, a few lines that call `git_state` once for the `eregion` package, and pass
   the result to `add_provenance` when results are saved.

Commits:

1. Add `git_state`, tested on a temporary repository: clean, changed, with an untracked file, and
   not a repository.
2. Add `add_provenance`, with a test that applying the stored diff to the stored commit gives back
   the changed file.
3. Record eregion's own state. Nothing in eregion saves through the container yet, so this waits
   for, or comes with, the code that does.

## 4. Open questions

- Is git asked when eregion is imported, or when a flow starts? Import is closest to the code that
  runs, but adds the call to every import, including `eregion --help`.
- What happens when a file is loaded, added to and saved again: is the first record replaced, or is
  a second one added? Replacing is simpler but loses who wrote the original data.
- Are the versions of numpy, astropy and so on worth recording too?
- Scripts and flow configs outside the eregion repository are not covered. `TaskResult.params`
  records task parameters already; is that enough?

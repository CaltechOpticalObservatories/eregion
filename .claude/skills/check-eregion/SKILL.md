---
name: check-eregion
description: Tell whether a change to eregion broke the public API, the geometry and slicing, or the maths, and say which. Use after refactoring a module, renaming or moving anything public, changing region or slice handling, touching focal-plane assembly, or before and after a release, when the question is "did I break something" rather than "does the pipeline run". Diffs the public surface against a committed baseline and checks physical invariants that survive refactors.
---

# Checking eregion for regressions

Three kinds of breakage, told apart:

| layer | what it covers |
|---|---|
| geometry | regions, slices, readout direction, focal-plane placement |
| invariants | gain, read noise, PTC linearity, overscan subtraction, masked reductions |
| api | public classes, methods, functions and pydantic fields, against a committed baseline |

Read the result as a pair:

- **API clean, invariants failing** — the maths moved under a stable surface. A pure API
  diff cannot see this, which is why both exist.
- **API dirty, invariants clean** — a rename or signature change; behaviour intact.
- **Both dirty** — a redesign. Re-cut the baseline once it is intentional.

The checker is **`.claude/skills/check-eregion/checker.py`**. Verdicts come from the repo's
own tests under `tests/`, so there is one definition of each check; the checker groups them
and adds measured values. To run the pipeline rather than check it, use the
**`run-eregion-ptc`** skill.

All paths are relative to the repo root. Verified on macOS 15 (Darwin 25.3), Python 3.13,
in this repo's `.venv`.

## Setup

```bash
source .venv/bin/activate
```

## Run (agent path)

```bash
source .venv/bin/activate
python .claude/skills/check-eregion/checker.py all
```

~26 s. Output:

```
  PASS  geometry tests        30 passed in 6.18s
  PASS  invariants tests      10 passed in 8.06s
  PASS  api tests             4 passed in 1.52s
  PASS  gain recovery         chan_1=1.990, chan_2=1.986 e-/ADU (injected 2.0, tol 0.25)
  PASS  ptc linearity         chan_1: R2=0.99999 gain=2.002, chan_2: R2=0.99989 gain=2.007 (R2 > 0.999)
  PASS  read noise            chan_1=5.171, chan_2=5.156 e- (injected 5.0, tol 10%)
  PASS  overscan subtraction  worst residual mean +0.0407 ADU over 8 outputs (tol 0.5)
  PASS  api surface           0 removed, 0 changed, 0 added (baseline 0.0.1.dev53+g31e36c677)

[checker] 8/8 passed
```

Exit code is 1 if any row fails. Subcommands, when you know which layer you touched:

```bash
python .claude/skills/check-eregion/checker.py geometry     # ~7 s
python .claude/skills/check-eregion/checker.py invariants   # ~16 s, runs the PTC chain twice
python .claude/skills/check-eregion/checker.py api          # ~3 s
```

`-v` restores eregion's per-image INFO logging, off by default so the table stays readable.
`--show-added` lists new API names, which never fail the check.

## The API baseline

`tests/baseline/eregion_api.json` — 1106 public names across 58 modules. Removals and
signature changes fail; additions are reported and do not.

Regenerate after an **intentional** API change, and re-cut it when a release is tagged:

```bash
python -m tests.synthetic.api_snapshot --write tests/baseline/eregion_api.json
git diff --stat tests/baseline/eregion_api.json
```

Always read the diff before committing a regenerated baseline. Regeneration is how a real
removal hides, so the checker makes removals loud and additions quiet.

Check without the skill:

```bash
python -m tests.synthetic.api_snapshot --check tests/baseline/eregion_api.json; echo $?
```

## Direct invocation

The checks are library code under `tests/synthetic/`, importable without pytest:

```bash
python -c "
from pathlib import Path
import tempfile
from tests.synthetic import build as B, detector as D, pipeline as P, regions as R
build = D.two_channel()
with tempfile.TemporaryDirectory() as t:          # images read lazily: stay inside the with
    info = B.build_dataset(Path(t), build, pattern='noise')
    images = B.load_images(build, info['raw'])
    print(P.recovered_gain(P.ptc_chain(images)['table']))
    for oid, out in images[0].outputs.items():
        rep = R.partition_report(out)
        print(oid, {k: v['ok'] for k, v in rep['checks'].items()})
"
```

| module | what it gives you |
|---|---|
| `detector.py` | `two_channel()`, `parallel_axis_x()`, `four_corner()`, `decoupled_ext()`, `focal_plane_tiles()`, all in `ALL_BUILDERS` |
| `build.py` | `build_dataset(dir, build, pattern=...)` writes config + FITS; `load_images()` returns an `ImageBundle` |
| `frames.py` | `coord_frame` (`y*1000+x` per pixel), `region_frame` (one constant per region), `noise_frame` |
| `regions.py` | `partition_report(output)`, `readout_order(output)`, `region_pixels(output, name)` |
| `pipeline.py` | `ptc_chain(images)` and the statistics drawn from its table |
| `api_snapshot.py` | `snapshot()`, `diff(old, new)`, `format_diff()` |

Patterns matter: `coords` and `regions` make a slicing mistake an exact equality failure
naming the wrong pixel, while `noise` is the only one with usable statistics.

## Test

The checker's verdicts are these files; run them directly for full pytest output:

```bash
python -m pytest tests/test_geometry_slicing.py tests/test_focalplane_assembly.py -q
python -m pytest tests/test_invariants.py tests/test_api_surface.py -q
python -m pytest tests -q          # whole suite: 435 passed, 8 deselected, ~12 s
```

`pyproject.toml` deselects `slow` and `viz` by default. Run the plotting checks with
`python -m pytest tests -q -m viz`: 5 passed, ~2 s. The `Tests` workflow runs them as their
own step.

## Gotchas

- **A reversed amplifier's scans run backwards.** `src/eregion/configs/detectors/deimos_sci.yaml`
  output F writes `serial_prescan: !slice [2187, 2137]` against
  `serial_overscan: !slice [1113, 1093]`, prescan stop *above* overscan
  start, and `_between()` in `datamodels/output.py` answers with `step=-1`. Compare the two
  scans' positions; never assume the prescan is the lower one. Getting this wrong returns
  an empty or oversized region, and every statistic over it is then silently computed on
  the wrong pixels.
- **An empty region is the quiet failure mode.** `_between()` returns a valid but empty
  slice rather than raising, so a mean over it is `nan` and a sum is `0.0`. But
  `parallel_prescan: !slice [0, 0]` is a legitimate declaration in shipped configs, so only
  an *undeclared* empty region is a fault. `regions.declared_empty()` draws that line.
- **xarray `.loc` includes the stop.** `to_label_slicer` moves each stop back one step, and
  `focalplaneimage.py:173` writes `slice(y_min, y_max - 1)` for the same reason. An
  off-by-one here still partitions cleanly, so the partition check alone misses it;
  `declared_in_bounds` and `width_matches_declaration` are what catch it.
- **`parallel_axis` swaps which axis the serial scans slice.** Every shipped detector
  config uses `'y'` (47 occurrences, zero `'x'`), so `'x'` is exercised only by
  `detector.parallel_axis_x()`. Code that hardcodes axis 0 for parallel passes the whole
  shipped suite.
- **Non-square tiles cannot be rotated 90°.** `FocalPlaneImage` sizes its destination slice
  from `x_size`/`y_size` while `flip_and_rotate` transposes the tile, so it raises
  `ValueError: could not broadcast input array from shape (32,64) into shape (64,32)`. It
  raises rather than mis-placing, so this is recorded as a limitation test in
  `test_focalplane_assembly.py`, not an `xfail`.
- **The invariants are not a golden master.** Switching `MasterBias` from `median` to
  `mean` passes: the combined noise goes from 1.832× to 2.000× below a single frame, and
  the √N check spans both. That is correct — both combines do average noise down. A combine
  that does *not* average fails it with `chan_1: 2.5909 ADU from 4 frames, single frame
  2.5909, expected about 1.2955`. Do not tighten the tolerance to catch median-vs-mean;
  that would turn an invariant into a baseline needing re-cutting on every intentional
  change.
- **`load_images` loads on demand.** It passes `data_on_demand=True`, so a `DetImage`
  reads its FITS file the first time you touch its data. Build inside a
  `TemporaryDirectory` and use the bundle after the `with` block and you get
  `IndexError: list index out of range` from `_select_header_and_data`, preceded by an
  `Error loading FITS file ... No such file or directory` on the ERROR logger. Do the work
  inside the block.
- **The API snapshot scrubs three kinds of noise, and has to.** Instance addresses
  (`<typer.models.ArgumentInfo object at 0x1148e5400>`) differ every run — 19 false
  "changed" entries without scrubbing. numpy's `NDArray[floating]` renders expanded in
  2.3.4 and aliased in 2.5.5. And a callable inside a default (`which={'mean': np.ma.mean,
  ...}`) reprs as `<numpy.ma.core._frommethod object>` in 2.3.4 and `<function mean>` in
  2.5.5. All three become `<opaque>` or a canonical form, so the 3.12/3.13 matrix agrees
  with one baseline. The surrounding dict keys survive, so dropping a statistic from a
  `which=` default is still caught. Verified: the same baseline passes under both numpy
  versions, and a real added parameter still reports `CHANGED`.

## Troubleshooting

| symptom | fix |
|---|---|
| `ModuleNotFoundError: No module named 'tests'` | run from the repo root, or let `checker.py` set `sys.path` — it derives the root from its own location |
| `api baseline  missing: .../eregion_api.json` | `python -m tests.synthetic.api_snapshot --write tests/baseline/eregion_api.json` |
| API diff shows many `CHANGED` after an unrelated edit | a dependency upgrade moved a `repr` the scrubber does not yet cover; read one entry before re-cutting, and widen `_scrub` rather than the baseline |
| geometry fails only for `two_channel` / `four_corner` | those are the builders with a reversed amplifier; suspect scan direction |
| invariants fail but geometry passes | the maths moved; the regions are still right |
| `ValueError: n must be at least one` | an upstream filter returned no images, so a lazy batch size came out 0 |
| checker prints a pytest summary but no detail | run the file directly for the full traceback: `python -m pytest tests/test_invariants.py -q` |

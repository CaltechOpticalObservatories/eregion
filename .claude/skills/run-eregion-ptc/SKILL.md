---
name: run-eregion-ptc
description: Build, install, run and drive eregion's PTC pipeline end to end. Use when asked to run, start, smoke-test, screenshot or plot eregion, to execute a PTC or calibration flow YAML, or to check that a change to a task, datamodel or core algorithm works in the real pipeline rather than only in tests. Covers the PTC path only: image creation, overscan subtraction, masking, master bias, bias subtraction and PTC.
---

# Running eregion's PTC pipeline

eregion is a library plus an `eregion` CLI that executes YAML-defined DAGs of detector
tasks. There is no GUI and no server. It is driven two ways, both covered by one script:

- **Direct invocation** — tasks called in-process on `DetImage` objects. This is the layer
  almost every change touches (`datamodels/image.py`, `tasks/*`, `core/*`).
- **Flow** — a flow YAML through `FlowRunner`, or the same YAML through `eregion run`.

The driver is **`.claude/skills/run-eregion-ptc/driver.py`**. It writes its own synthetic
detector config and FITS frames, so it needs no detector data and nothing in `data/`.
The detector, the frames and the PTC chain come from `tests/synthetic/`, the repo's shared harness, so
pytest and this driver build identical data from one definition; only that package is
imported from the repo, which leaves the driver working against an installed wheel.
It injects a known gain of 2.0 e-/ADU and asserts the pipeline recovers it, so a pass
means the numbers are right, not just that nothing crashed.

All paths below are relative to the repo root. Verified on macOS 15 (Darwin 25.3), Python
3.13, in this repo's `.venv`, and from a fresh wheel-only venv outside the repo.

## Prerequisites

Python 3.12 or 3.13 (`pyproject.toml` pins `>=3.12,<3.14`). No system packages: every
dependency is a wheel, including astropy, xarray, h5netcdf and lacosmic.

## Setup

The repo already carries a working `.venv`. Use it:

```bash
source .venv/bin/activate
```

From scratch instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,test]'
```

## Run (agent path)

Everything the driver writes goes under `--out`; it never touches the repo.

```bash
source .venv/bin/activate
python .claude/skills/run-eregion-ptc/driver.py all --out /tmp/eregion-driver -q
```

~11 s. That runs, in order:

| command | what it does |
|---|---|
| `gendata` | writes `detector.yaml` and 12 FITS frames (4 bias, 2 each at 0.5/1/2/4 s) under `--out` |
| `flow`    | runs eregion's own `configs/flows/ptc_example.yaml` through `FlowRunner`, saves results, checks the gain |
| `tasks`   | **direct invocation**: `ImageCreator` → `ScanSubtraction` → `MasterBias` → `SigmaClipMasking` → `BiasSubtraction` → `PTC`, each called in-process |
| `plot`    | renders `eregion_smoke.png`: both channels with their scan regions shaded, plus the PTC curve against the injected-gain line |

Run one at a time with the same `--out`; `gendata` is implied if the frames are not there.
`-q` silences the per-image INFO logging, which otherwise buries the output.

`gendata` also takes `--pattern`, for looking at geometry rather than statistics:

| pattern | pixel values | use |
|---|---|---|
| `noise` (default) | bias + read noise, shot noise in the image area | the only one with usable statistics |
| `coords` | `y * 1000 + x` in full DetImage coordinates | a pixel states where it belongs, so a slicing bug is an exact equality failure |
| `regions` | one constant per region (prescan 1, image 2, overscan 3, image 5) | read a region back and it must hold one value |

The pipeline commands refuse a non-`noise` pattern, and refuse to reuse a `--out` that
holds fingerprint frames:

```
driver.py: error: --pattern coords only applies to gendata; the pipeline commands need
the noise pattern to produce meaningful statistics
driver.py: error: /tmp/eregion-driver holds 'coords' frames, which carry no noise; run
`gendata` (or pass a different --out) before flow
```

To check geometry rather than run the pipeline, use the **`check-eregion`** skill.

A good `all` ends with:

```
[tasks] PTC -> 8 rows x 142 cols
det_id output  exptime        mean   std_0-1   variance  gain_e_per_adu
 det_1 chan_1      4.0 1800.059974 42.537453 904.717458        1.989638
 det_1 chan_2      4.0 1800.076222 42.571569 906.169239        1.986468
[check] gain recovered [1.99, 1.986] e-/ADU vs injected 2.0 -> OK
[plot] wrote /tmp/eregion-driver/eregion_smoke.png (235520 bytes)
```

**Look at the PNG.** It is the only visual check this project has; a broken slicer or
readout direction shows up there long before it shows up in a number.

### Changed one function, not the pipeline

`tasks` is the entry point for that. It prints region shapes and means per output, so a
change to a slicer, a reduction or a mask shows up directly:

```bash
python .claude/skills/run-eregion-ptc/driver.py tasks --out /tmp/eregion-driver -q
```

```
[tasks] DetImage det_1: shape (256, 320), dataset vars ['data'], outputs ['chan_1', 'chan_2']
  chan_1: full(256, 160) mean= 1000.00  image(236, 120) mean=  999.99  s_overscan(236, 20) mean= 1000.01
  chan_2: full(256, 160) mean=  999.98  image(236, 120) mean=  999.98  s_overscan(236, 20) mean= 1000.03
```

For something smaller still, `tests/image_helpers.py` builds an 8x12 two-output `DetImage`
with no file I/O at all — import it in a throwaway script rather than growing the driver.

### Against real DEIMOS data

`data/` is untracked and ~4.7 GB; it is not on a clean machine. When it is present:

```bash
mkdir -p /tmp/deimos-det1 && ln -sf "$PWD"/data/deimos/sample_ptc/*SCI_1_*.fits /tmp/deimos-det1/
python .claude/skills/run-eregion-ptc/driver.py deimos --out /tmp/eregion-deimos \
  --data /tmp/deimos-det1 \
  --detector src/eregion/configs/detectors/deimos_sci.yaml -q
```

38 s for 7 frames of one detector. It recovers ~2.6 e-/ADU on real DEIMOS frames.
The flow filters flats at the PTC node, so passing `*.fits` here is safe.
`deimos` injects `guess_image_type_from_filename_DEIMOS` and `load_image_fits_DEIMOS` into
the same flow; those frames need them, because nothing in their headers says bias or flat.
The gain assertion is off here — the true gain is unknown.

Symlinking one detector's frames keeps it short. All 56 files of
`data/deimos/sample_ptc` across 8 detectors took **5 m 45 s**.

## Run (CLI path)

The driver has no flow YAML of its own: it runs the shipped example, so the same file
goes through the CLI unchanged.

```bash
D=/tmp/eregion-driver
C=$(python -c "from importlib.resources import files; print(files('eregion.configs').joinpath('flows/ptc_example.yaml'))")
eregion validate "$C" \
  --var DETECTOR_CONFIG=$D/detector.yaml \
  --var "BIAS_INPUT_SOURCE=$D/raw/*bias*.fits" \
  --var "INPUT_SOURCE=$D/raw/*.fits" \
  --var OUTPUT_DIR=$D/cli_results
```

`validate` builds the DAG, dry runs it with dummy results and prints the plan without
executing a task — the fastest way to check wiring between nodes. Swap `validate` for
`run` to execute it. Both exit non-zero on failure.

## Test

```bash
source .venv/bin/activate
python -m pytest tests -q
```

12 s, `435 passed, 8 deselected`. `testpaths = ["tests"]` in `pyproject.toml` keeps a bare
`pytest` from trying to collect `playground/`.

`addopts` deselects the `slow` and `viz` marks; run those with `-m slow` or `-m viz`.
`-m viz` gives `5 passed` and writes PNGs to the gitignored `tests/output/`.

To check for regressions rather than run the pipeline, use the **`check-eregion`** skill.

## Build

```bash
python -m pip install --upgrade build
python -m build
```

3 s. To check the wheel the way CI does, install it into a venv with no repo on the path:

```bash
python3 -m venv /tmp/wheelcheck
/tmp/wheelcheck/bin/python -m pip install dist/eregion-<version>-py3-none-any.whl
cd /tmp && /tmp/wheelcheck/bin/python -c "import eregion, eregion.core, eregion.datamodels, eregion.flow, eregion.tasks, eregion.utils, eregion.configs; print('OK', eregion.__version__)"
```

Name the wheel explicitly — see Gotchas. The driver runs unchanged in that venv.

## Gotchas

- **Clear `dist/` before installing the wheel.** With stale `eregion-0.1.0` artifacts
  beside the fresh ones, `pip install dist/*.whl` hands pip two versions of the same
  package and it answers `ERROR: ResolutionImpossible`. CLAUDE.md's build block now opens
  with `rm -rf dist/` for this reason.

- **`--var` values are read as YAML, so a few of them are not the string you typed.**
  `--var TRIM_SCAN_START=6` is the int 6 (which is the point: the task compares it against
  0 and a string raises `TypeError`), but `--var IMAGE_TYPE=no` is `False` and
  `--var RUN_ID=007` is `7`. Quote one you need as a string: `--var 'IMAGE_TYPE="no"'`.
  A bare glob (`*.fits`) is YAML's alias marker and will not parse, so it is kept as the
  string it was — but write the path form (`"$D/raw/*.fits"`) anyway.

- **Installing the wheel into `.venv` replaces the editable install.** Running CLAUDE.md's
  build block leaves `import eregion` resolving to `site-packages`, so later edits under
  `src/` have no effect and tests quietly run against the old code. Put it back with
  `python -m pip install -e '.[dev,test]'`.

  **`NaN` is not `None`**, so it passes the `non_null` filter, fails the
  `all(isinstance(...))` test, falls through every branch, and hits the final `TypeError`.
  Check the column for `NaN` before you suspect the arrays. 

- **`_choose_minimal_numpy_dtype` is order-dependent.** The guard that keeps Python floats
  in float64 (`io_utils.py:227`, added in `dc04e8a`) is `if isinstance(v, float) and mintp
  is None`, so it can only fire on the *first* value. Measured:
  `_fits_column_from_list([1, 0.1], 'x', None)` gives `format='E'` and stores `0.1` as
  `0.099975586`, while `[0.1, 1]` gives `format='D'` and keeps it. A column whose first
  element is an int and whose rest are floats loses precision on save.

- **A PTC table is ~140 columns**, several of them ndarray-valued,
  so `print(table)` is unreadable. Use `tests.synthetic.pipeline.ptc_summary()`. Column suffixes are
  per frame: `_0` and `_1` are the two frames of a flat pair, `_0-1` their difference.
  The shot-noise variance is `std_0-1**2 / 2`, so gain = `mean / variance` in e-/ADU.

- **`runner.results` is keyed `'flow.node'`, not `'node'`.** `runner.results["make_ptc_table"]`
  raises `KeyError`; the key is `"ptc_flow.make_ptc_table"`. The driver's `node_result()`
  takes either.

- **`DetImage.data` is the `data` DataArray, not the Dataset.** For the whole thing — data,
  masks, labels — use `.dataset`. `img.data.data_vars` raises `AttributeError`.

- **Region access is `get_var`/`set_var`, not `get`/`set`**:
  `output.get_var("data", region="serial_overscan")`. Regions are `'full'`, `'image'`,
  `'serial_prescan'`, `'serial_overscan'`, `'parallel_prescan'`, `'parallel_overscan'`.

- **An `ImageBundle`'s dataframe is `bundle.list`**, not `.table` or `.dataframe`. Filter
  with a call: `bundle('type == "bias"')`.

- **Scan slices in a detector YAML are in full-array coordinates, and the direction
  matters.** `_between(prescan, overscan)` in `datamodels/output.py` takes `step=-1` when
  `prescan.stop > overscan.start`, which is how a right-hand amplifier is expressed —
  `serial_prescan: !slice [320, 300]`, `serial_overscan: !slice [180, 160]`. Get it
  backwards and the image region comes out empty with no error. The `plot` panels mark
  the readout pixel with a red X; check it sits in the corner you meant.

- **eregion's logging is per image and drowns everything.** `configure_logger` pins each
  named logger to INFO with its own handler and `propagate=False`, so raising the root
  level does nothing. The driver's `-q` uses `logging.disable(logging.INFO)`, which is the
  cutoff that does work.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'utils'` during test collection | you ran pytest from the repo root; use `python -m pytest tests` |
| `ERROR: ResolutionImpossible` installing the wheel | two versions in `dist/`; name the wheel file |
| `TypeError: Unsupported dataframe column '...' with values of type ndarray` | the column mixes arrays with `NaN`, not an unsupported type. A PTC table went ragged because non-flats reached the PTC node; filter to flats |
| `ValueError: n must be at least one` in `preprocessing.lazy_run` | the upstream bundle filtered to zero images, so the batch size is 0. Usually the identifier did not set `type` as the query expects — real DEIMOS frames need `identifier_func`, synthetic ones need `IMAGETYP`/`EXPTIME` headers |
| `KeyError: 'make_ptc_table'` | `runner.results` is keyed `'flow.node'` |
| `Error: Failed to build flow from '...': No module named 'eregion.package'` | expected: `configs/flows/example.yaml` is a documented template whose `task:` values are placeholders. It is not runnable |
| flow finishes but `results/` holds files from an earlier run | `SaveResult` does not clear the directory; the driver deletes it first |

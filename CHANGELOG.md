# Changelog

## Unreleased

### Added
- Arithmetic on detector images: `Output`, `DetImage` and `FocalPlaneImage` have `add`, `subtract`, `multiply`,
  `divide` (and the general `unary_op` / `binary_op`), and the operators `+ - * /` including reflected forms such as
  `1 - image` and `2 / image`. Operations can be limited to a named region of an output ('full', 'image',
  'serial_overscan', ...), OR the masks of the two operands and propagate a 'std' data variable (operands are
  treated as independent). `DetImage`/`FocalPlaneImage` operations return a new object unless `inplace=True`;
  `Output.add`/`subtract`/... change the parent image in place, while `Output` operators return an `xr.DataArray`.
- `Output.reduce` / `Output.stats` (and on `DetImage`, `FocalPlaneImage`): masked statistics of a named region, per
  output or per detector.
- `DetImage.copy()`, a cheaper replacement for `copy.deepcopy`.
- `core`: `arithmetic`, `propagate_std`, `as_masked_array`, `reduce_array`, `check_mask_aware`.
- `utils`: `to_slicer` and `to_label_slicer` (pure; they replace `decrease_slicer_stop_index`, which changed its
  argument in place).
- `tests/synthetic/`: a file-backed synthetic harness, the on-disk complement to
  `tests/image_helpers.py`. `detector.py` builds detector configs (two channel, `parallel_axis: 'x'`, four readout
  corners, decoupled `ext_slice`/`data_slice`, focal-plane tiles); `frames.py` writes a `y*1000+x` coordinate
  fingerprint, one constant per region, or realistic noise; `build.py` writes config and FITS and loads them back;
  `regions.py` checks a region partition and readout order; `pipeline.py` runs the PTC chain and the statistics
  drawn from it; `api_snapshot.py` snapshots and diffs the public surface.
- `Tests` CI workflow: the suite on Python 3.12 and 3.13, the `viz` mark, the API baseline diff, the duplication
  check, and an end-to-end PTC run on synthetic frames with a known gain. `Build` is unchanged, so a packaging
  failure and a test failure stay separate.
- `tests/synthetic/duplication.py` and `test_duplication_check.py`: report logic that a skill script and the
  harness each define separately. Compares normalised code lines, so a renamed constant or an inlined call chain
  is caught where a name-collision check saw one of the four duplications that were there. Imports do not count,
  and `IGNORED` holds the scaffolding every script of that shape carries.
- Tests: `test_geometry_slicing.py` (regions partition, `parallel_axis: 'x'`, readout order, `set_var(region=)`
  round trip, `ext_slice`/`data_slice` decoupling, mask x region), `test_focalplane_assembly.py` (tile placement,
  flips and rotation), `test_invariants.py` (gain, read noise, PTC linearity, overscan subtraction, master bias
  averaging, shape conservation, arithmetic and reduction identities) and `test_api_surface.py` against
  `tests/baseline/eregion_api.json`.

### Changed
- **`--var KEY=VALUE` reads VALUE as YAML**, the rule `${NAME:default}` inside a config already used, so a
  variable has the same type whichever way it arrives: `--var TRIM_SCAN_START=6` is the int 6 and
  `--var IDENTIFIER_FUNC=null` is None. Before, every value was a string, which a task expecting a number or
  None could not use. A value YAML cannot read, such as the glob `*.fits`, is kept as the string it was; quote
  one YAML would otherwise type (`--var 'IMAGE_TYPE="no"'`).
- `configs/flows/ptc_example.yaml` no longer hardcodes the DEIMOS reader. The identifier and file loader
  (`${IDENTIFIER_FUNC}`, `${FILELOADER_FUNC}`) and the overscan trim (`${TRIM_SCAN_START}`, `${TRIM_SCAN_END}`)
  are variables, each defaulting to the task's own default, so the example runs on any detector whose headers
  carry `IMAGETYP`/`EXPTIME` without passing anything but the four paths.
- **One Dataset per image.** A `DetImage` keeps its data, masks and labels in one `xr.Dataset` (`img.dataset`), named
  by kind: `<prefix>_mask` vars are bool masks, `<prefix>_label` vars integer labels (0 is background), anything
  else is data. Masks cover the whole image, so a mask set on one output exists (all False) on the others.
  `'combined'`, `'all'`, `'mask'` and `'label'` are reserved names. `FocalPlaneImage` mosaics every kind the same
  way. The cosmic ray labels are now `cosmic_ray_label`.
- **One get/set API on DetImage, Output and FocalPlaneImage.** `region` is a pixel slicer, or on Output a region name
  ('image', 'serial_overscan', ...). `masks` is `'combined'`, a mask name, a list of names, or `None`.

  | Old | New |
  |---|---|
  | `img.get_data(name)`, `img.labels[name]`, `img.masks[name]` | `img.get_var(name, region=None)` |
  | `img.get_data('all')` | `img.dataset` (all vars), `img.data_names` / `mask_names` / `label_names` |
  | `img.get_mask(key)`, `img.combined_mask` | `img.get_mask(masks='combined', region=None)`, always a bool array |
  | `img.get_masked_array(...)`, `img.get_masked_data(...)` | `img.get_masked(name, masks, region, mask_invalid)` |
  | `img.set_data(array)`, `img.set_data_slice(...)`, `img.set_labels(...)` | `img.set_var(name, values, region=None)` |
  | `img.set_data(dataset)` | `img.set_vars(mapping_or_dataset)` |
  | `img.masks = None` | `img.remove_vars(*img.mask_names)` |
  | `DetImage(data=loader)`, `img.set_data(loader)` | `DetImage(loader=loader)`, `img.set_loader(loader)`, `img.load()` |
  | `output.get_output_data`, `get_image_region`, `get_region`, `get_prescan`, `get_overscan`, `get_scan` | `output.get_var(name, region='image' / 'serial_overscan' / ...)` |
  | `output.get_scan(..., corner=True)` | `output.get_var(region=output.region_slicer('serial_overscan', corner=True))` |
  | `output.image_region` | `output.region_slicer('image')` |
  | `output.set_mask(key, mask)` | `output.set_var('<prefix>_mask', mask, combine=True)` |
  | `output.set_data_in_parent(values, slicer)` | `output.set_var('data', values, region=slicer)` |
  | `output.get_output_mask`, `output.combined_mask`, `output.masks` | `output.get_mask(masks)`, `output.mask_names` |
  | `reduce`/`stats`/`show(data_var=, mask_key=, use_mask=, with_mask=)` | `name=`, `masks=` (`None` for no masking) |

- `set_var` checks names, dtypes, shapes and coordinates, and raises instead of NaN-filling or truncating.
  `get_var` may return a view of the image; write through `set_var`.
- `unload()` drops the data vars only (masks and labels stay). For an image without a loader it raises unless
  called with `discard=True`; SuperCombine uses that to unload every input, as before.
- netcdf files carry `eregion_format: 2`. Files from older versions load with their masks cast to bool and renamed
  `<name>_mask`, and `cosmic_ray_labels` renamed `cosmic_ray_label`.
- The `*_masked` image_type flags of the masking tasks report whether that task's mask exists.
- `datamodels/image.py` is split into `meta.py`, `output.py`, `image.py` and `bundle.py`; imports from
  `eregion.datamodels` are unchanged.
- `reduce`/`stats` raise `TypeError` for functions that ignore masks (e.g. `np.median`, scipy.stats functions);
  use a statistic name or a `numpy.ma` function. Unknown mask names raise `KeyError` instead of being ignored.
- Tasks use the new methods (bias, scan and difference-image subtraction, masked statistics, image copies), with
  unchanged results except that: integer pixel data is converted to float before arithmetic (float results written
  back into integer data were truncated); `BiasSubtraction` requires the master bias to have the same output ids
  and output class as the image; the masked statistics of PTC, MasterDark and TDI raise `KeyError` for an unknown
  mask key.

### Fixed
- `ptc_example.yaml` passed the overscan trim as `trim_stop`, a key `ScanSubtraction` never reads: it landed in
  `meta` unused and the trim silently stayed 0. The key is `trim_end`.
- `tests/test_ptc_visualization.py` built its synthetic table with a `std_diff` column, which `PTC.make_ptc_table`
  stopped producing before the test was written; `PTCCurvePlotter` reads `std`, so both tests failed with
  `KeyError: 'std'` from the day they landed. The `viz` mark being deselected by default hid it.
- `tests/test_entropy_performance.py` asserted only `np.isfinite(h)` and `delta > 0`, which hold for any finite
  value, and allowed 60 s / 90 s for work that takes 4-5 s. It now pins the closed-form Gaussian entropy
  `h = log2(sigma * sqrt(2 * pi * e))` and bin width `2**h * N**(-1/M)` to 1%, with 15 s / 20 s budgets. Dropping
  the Euler-Mascheroni term from the estimator now fails all three tests; before, it failed none.
- `DetImage.to_netcdf` accepts `pathlib.Path` and appends `.nc` instead of replacing the part of the name after
  the last dot; `ImageBundle.save` works again.
- `FocalPlaneImage` keeps detector masks that changed after the detector was added.
- `MasterBias`/`MasterDark` no longer turn a pixel masked in some frames into NaN: masked pixels are left out of the
  combination, and `count`/`std` reflect that. A master carries one mask, 'combine_mask' (pixels masked in every
  frame), instead of the first frame's masks, and no longer inherits the first frame's labels.
- `MasterDark.run(mask_key=...)` now uses `mask_key` for the combination; the master's stats use its 'combine_mask'.
- `TDIExtractPTC` no longer crashes on masked images; `n_masked` is a per-row count like the other statistics.
- `LinBin` no longer raises `KeyError` with the default `mask_key`, bins every mask along with the data, and uses
  `mask_key` for its statistics.
- `ImageBundle.load` restores the saved order (image_2 before image_10).

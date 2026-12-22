---
orphan: true
---

# TaskResult redesign

Status: design discussion, nothing implemented yet. This page records what has been
decided so far, what is only proposed, and what is still open. Tasks are migrated to the
new design by hand, one at a time, so every step below is meant to be small enough to
review line by line.

## 1. Where we are now

`TaskResult` (`src/eregion/datamodels/results.py`) is a Pydantic model that also implements
the `Mapping` protocol. One instance holds the whole output of a task run: a full
`ImageBundle`, a whole PTC table, and so on. Execution metadata (`params`, `upstream`,
`timestamp`) sits on the same object, outside the mapping view.

Lazy tasks and lazy flows merge batches with `TaskResult.combine()`, which merges each
field according to its runtime type: bundles and lists are concatenated, DataFrames and
arrays stacked, dicts merged, and anything else turned into a list. Saving is written by hand
in each result subclass.

Two existing classes already point towards the new design:

- `AtomicNoiseResult` / `NoiseResult` (`tasks/noise.py`) build one DataFrame from a list of
  small per-region results.
- `CCDPTCFitResultCollection` (`tasks/ptc_fitting.py`) stores results in a dict keyed by a
  NamedTuple, and `as_dataframe()` splits the key into columns.

## 2. Decisions

1. **No Pydantic.** Results keep dataclass-like behaviour (typed fields, defaults,
   descriptions) without full Pydantic models. Use **attrs**. Validation on construction is
   wanted in some cases and is done with attrs validators. **cattrs is not needed**: results do
   not serialize themselves field by field (see 6).
2. **Atomic results.** A result describes one thing, such as a single row of a PTC table or a
   single image subtraction, not a whole task run. Atomic results combine automatically
   into an aggregated result.
3. **Keyed by a NamedTuple.** Every atomic result carries a key, a NamedTuple whose type is
   not defined in advance. The key separates datasets by any suitable set of fields.
   - Keys are mostly created by the image creation task and passed down the flow.
   - Building a key dynamically from a result's own fields is wanted for some cases, but
     must be opt-in.
4. **Duplicate keys are allowed.** Example: statistics on individual flat frames of a large
   superflat run, where the only difference between results is the source file.
5. **Field markers decide how results combine.** Fields carry custom annotations
   (`typing.Annotated` markers). All four markers are needed from the start:

   | Marker | Field holds | When results are combined |
   |---|---|---|
   | `Column` (default) | a scalar | a DataFrame column, one row per result |
   | `ArrayColumn` | an array, length may vary between results | a DataFrame column with one array per cell |
   | `DataArrayVar` | an array, same dims in every result | one named `DataArray` per result in an `xr.Dataset`, named by its key (e.g. master bias per detector output) |
   | `DataTreeVar` | an array that may be ragged, with its own coordinates | one node per result in an `xr.DataTree`, named by its key |

   Most ragged data, such as histograms with different bin counts, is expected to use
   `ArrayColumn`.
6. **Storage formats.** Tables inside results are pandas DataFrames; arrays are xarray
   Datasets. A separate, planned binary container module (for example FITS) takes sets of
   those and writes them out.
7. **Keys on the pandas side.** Combined DataFrames are indexed by a `MultiIndex` built from
   the key, one level per key field. When exporting to FITS tables, the index levels are split
   into separate columns.
8. **Migration.** Tasks are migrated manually, one by one, so the old `TaskResult` and the
   new classes coexist until the last task has moved over.

## 3. Proposed design

These points follow from the decisions but have not been explicitly agreed.

### 3.1 Atomic result class

```python
from typing import Annotated

@task_result                     # wraps attrs.define(kw_only=True)
class NoiseRow(AtomicResult):
    noise:     Annotated[float, Column(unit="DN", description="...")]
    histogram: Annotated[np.ndarray, ArrayColumn()]
    psd:       Annotated[xr.DataArray, DataArrayVar(dims=("freq",))]
    exptime:   float             # no marker: Column

NoiseRow(key=img.key, noise=3.2, histogram=counts, psd=psd, exptime=30.0)
```

- The `@task_result` decorator is explicit rather than applied automatically by the base
  class, so that readers, IDEs and type checkers all see an attrs class.
- The decorator reads the markers and attaches matching attrs validators: `Column` holds a
  scalar, `ArrayColumn` an `ndarray`, `DataArrayVar`/`DataTreeVar` an `xr.DataArray` (with the
  declared dims, if given). Unit checks for pint quantities live on the marker too.
- Markers also carry unit and description, which end up in the DataFrame or Dataset for the
  container module to write.
- In modules that use `from __future__ import annotations`, annotations are stored as strings;
  the decorator reads them with `typing.get_type_hints(cls, include_extras=True)`.

### 3.2 Keys

- A helper builds a NamedTuple type from a dict of identifying values, cached by field names,
  so the same field names always give the same type.
- `ImageCreator` turns each image's `image_type` dict into a key and stores it on the
  `DetImage` (for example `DetImage.key`). Later tasks pass it on with `key=img.key`.
- `extend_key(key, output="A1")` returns a key with extra fields, for tasks that produce several
  results per image.
- Opt-in dynamic keys: a class may declare `key_from = ("det_id", "output")`, and its key is then
  built from those fields when the result is created.

### 3.3 Combining: `ResultSet`

- A `ResultSet` holds atomic results of one class, in the order they arrived, with repeated
  keys allowed. Every key in a set must be the same NamedTuple type.
- Combining two sets concatenates their entries, so merging lazy batches is `rs + batch`.
- `params`, `upstream` and `timestamp` belong to the set (once per flow node), not to each
  atomic result.
- `rs.as_dataframe()` builds the DataFrame from the `Column` and `ArrayColumn` fields, with the
  key as a `MultiIndex` (`pd.MultiIndex.from_tuples(keys, names=KeyType._fields)`).
  - A one-field key still gives a one-level `MultiIndex`, so code downstream has no special case.
  - Insertion order is kept; sorting is left to callers. Lookups on an unsorted index are slower
    and may raise pandas' `PerformanceWarning`.
  - Some pandas operations, such as `unstack()`, refuse repeated index entries.
  - A key field with the same name as a payload column is an error, raised when the set is
    combined (key types are not known when the class is defined).
- `DataArrayVar` fields are assembled with `xr.merge(..., join="exact")`, so results whose
  dimension sizes or coordinates differ raise an error instead of being padded with NaN.
- `rs.to_bundle()` gives an `ImageBundle`, for tasks not yet migrated.

### 3.4 Saving

- Saving goes through the container module: a `ResultSet` hands over its DataFrame(s) and
  Dataset(s), and the container writes them.
- FITS tables: `df.reset_index()` turns the index levels into columns. The level names are
  recorded in the file (for example in a header card) so that loading can call
  `set_index(names)` and rebuild the same key type.
- Large objects such as a `DetImage` inside a result are written separately (netCDF, as
  today).

### 3.5 Flow runner

- Accept the new result classes as a task's `task_result`.
- Collect the atomic results that `run()` / `lazy_run()` yield or return into a `ResultSet`.
- Lazy flows combine batches with `+`.
- Flow references work on a set: `flow.node` is the whole set, `flow.node.field` a column, and
  `flow.node('query')` filters on key fields.

## 4. Open questions

1. **xarray naming.** How a key names a `DataArrayVar` variable or a `DataTreeVar` node is not
   decided. Proposal: render the key as a string (`det_id=A,output=1` or `A/1`) and store the
   key fields in the variable's `attrs`, so the key can be rebuilt without parsing the name.
2. **Repeated keys on the xarray side.** Variable and node names must be unique. Options:
   numbered suffixes, an error for `DataArrayVar` / `DataTreeVar` fields only, or requiring such
   classes to have keys that tell repeats apart (for example by including the filename).
3. **Several array fields in one class.** One Dataset per field (`rs.as_datasets()` returning
   `{"psd": Dataset, ...}`) or one Dataset with names such as `psd:<key>`.
4. **What a `ResultSet` stores internally.** Proposed: the atomic results themselves, building
   DataFrames and Datasets when asked. The alternative is storing the DataFrame and Dataset
   directly, which is faster for large sets but makes adding and retrieving results more work.
5. **Array fields with no marker.** Proposed: an error when the class is defined, rather than
   silently treating the array as a scalar `Column`.
6. **Fields that fit no marker,** such as a `DetImage` or a DataFrame inside one result. A further
   marker may be needed; until then the decorator rejects such fields.
7. **Name of the new base class.** `AtomicResult` is a working name for the migration period;
   it may be renamed to `TaskResult` once the old class is gone.

## 5. Implementation steps

Each step adds new code alongside the old and is reviewed on its own. Existing behaviour does
not change until step 8.

1. Key helpers: build and cache NamedTuple types, `extend_key()`. No new dependencies.
2. `AtomicResult` base and `@task_result` decorator; adds `attrs` to `pyproject.toml`.
3. The four field markers and the validators the decorator attaches.
4. `ResultSet`: ordered entries, repeated keys, `+`, one key type per set.
5. `ResultSet` to DataFrame with a key `MultiIndex` (`Column`, `ArrayColumn`).
6. `ResultSet` to `xr.Dataset` / `xr.DataTree` (`DataArrayVar`, `DataTreeVar`), once the xarray
   naming questions are settled.
7. Opt-in `key_from`.
8. Flow runner support for new-style results, kept to a minimal diff.
9. `ImageCreator` attaches a key to each `DetImage`.
10. Migrate the first task (`NoisePSD`, whose `AtomicNoiseResult` is already close), then the
    others one at a time.

The binary container module (writing DataFrames and Datasets to FITS) is separate work.

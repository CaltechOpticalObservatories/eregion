---
orphan: true
---

# TaskResult redesign

Status: steps 1 to 8 of section 5 are implemented in `eregion.experimental`, on stacked
branches `trr-01-…` to `trr-08-…`; step 9 (flow runner) is next. Existing tasks do not use the
new classes yet. This page records what has been decided so far, what is only proposed, and what
is still open. Tasks are migrated to the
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

### 2.1 Classes and names

1. **No Pydantic.** Results keep dataclass-like behaviour (typed fields, defaults,
   descriptions) without full Pydantic models. Use **attrs**. Validation on construction is
   wanted in some cases and is done with attrs validators. **cattrs is not needed.**
2. **Three classes**, named for users who are astronomers rather than software engineers (no
   "atomic" terminology):
   - **`TaskResult`**: one result, such as a single row of a PTC table or a single image
     subtraction, rather than a whole task run. Frozen (immutable once created), for now: the
     aggregate shares arrays with the results it was built from, so they must not change
     afterwards. A task therefore computes every value before creating the result.
   - **`TaskResultCollector`**: mutable; gathers `TaskResult`s as a task or batch produces them.
   - **`AggregateTaskResult`**: frozen; built from a collector, holding the combined DataFrames,
     Datasets and image bundles. This is what flows pass on and what gets saved.

3. **One `TaskResult` class per task**, for now. A task that would produce two kinds of result
   with different keys is split into two tasks. This was chosen for simplicity, knowing it is
   hard to take back; the public interface should avoid assuming it where that costs nothing.

### 2.2 Keys

4. **Every `TaskResult` carries a key**, a NamedTuple whose type is not defined in advance. The
   key separates datasets by any suitable set of fields.
   - Keys are mostly created by the image creation task and passed down the flow.
   - Building a key dynamically from a result's own fields is wanted for some cases, but must
     be opt-in.
5. **Repeated keys are allowed.** Example: statistics on individual flat frames of a large
   superflat run, where the only difference between results is the source file.

### 2.3 Fields and how they combine

6. **Field markers decide how results combine.** A marker is attached to a field in either of
   two ways, which give the same result: a field function on the right of `=`, like
   `dataclasses.field()` (`mean: float = column(target="ptc")`), or a `typing.Annotated`
   annotation (`mean: Annotated[float, Column(target="ptc")]`). `Annotated` alone was found
   clunky, hence the field functions; both are supported. All of these markers are needed from
   the start:

   | Marker | Field holds | In the `AggregateTaskResult` |
   |---|---|---|
   | `Column` | a scalar | a DataFrame column, one row per result |
   | `ArrayColumn` | an array, length may vary between results | a DataFrame column with one array per cell |
   | `DataArrayVar` | an array, same dims in every result | one named `DataArray` per result in an `xr.Dataset`, named by its key (e.g. master bias per detector output) |
   | `DataTreeVar` | an array that may be ragged, with its own coordinates | one node per result in an `xr.DataTree`, named by its key |
   | `ImageVar` | an image | the images gathered into an image bundle |

   Most ragged data, such as histograms with different bin counts, is expected to use
   `ArrayColumn`.
7. **Several fields can share one DataFrame.** Column markers (`Column`, `ArrayColumn`) take
   `target=` (which DataFrame) and `column_name=` (the column's name, defaulting to the field's
   attribute name).
8. **Unknown types are errors**, for now. A scalar field with no marker is a `Column`; an array,
   or any other type, with no marker is an error when the class is defined. There should be a
   way to attach custom combination rules at the `TaskResult` class level for further types.
9. **`ImageVar` is only loosely coupled to `DetImage`**.
10. **No DataFrames or string-keyed dicts inside a `TaskResult`.** A DataFrame inside one result
    is not an intended use. Dicts whose string keys stand for columns are what `TaskResult`
    exists to replace, so there is no marker that spreads a dict into columns. Instead, a
    classmethod `from_dict()` builds a `TaskResult` from a dict, matching **field names only**
    (not `column_name`).

### 2.4 Storage

11. **Formats.** Tables are pandas DataFrames; arrays are xarray Datasets. A separate, planned
    binary container module (for example FITS) takes sets of those and writes them out.
12. **Keys on the pandas side.** DataFrames are indexed by a `MultiIndex` built from the key,
    one level per key field. When exporting to FITS tables, the index levels are split into
    separate columns.
13. **Keys on the xarray side.** A `DataArrayVar` variable or `DataTreeVar` node name is only a
    readable label; the actual key is stored in the variable's or node's `attrs`, so it can always
    be retrieved.
    - `DataArrayVar`: the key values joined with `|`, e.g. `A|1|30.0`. (`.` is unsuitable because
      values may be floats, and `_` and `\` were also considered and rejected. '/' was rejected because of its special meaning in HDF5 and/or NetCDF4 dataset spacings, and indeed in `DataTree` storage)
    - `DataTreeVar`: one tree level per key field, e.g. `/A/1/30.0`.
    - Repeated keys are an error for these two markers. They stay allowed for column markers.

### 2.5 Migration

14. **Tasks are migrated manually, one by one,** so the old and new classes coexist for a while.
15. **The new classes live in a separate module that is clearly experimental**, with a note in
    its docstring and in the docs, and a warning emitted once on import. The old `TaskResult`
    stays untouched until the last task has moved over. Two renames over the course of the
    migration (out of the experimental module, and the old name's deprecation) are acceptable.

## 3. Proposed design

These points follow from the decisions but have not been explicitly agreed.

### 3.1 A `TaskResult` class

With field functions:

```python
from eregion.experimental.results import TaskResult, task_result, column, array_column, data_array_var

@task_result                     # wraps attrs.define(kw_only=True)
class PTCRow(TaskResult):
    mean:  float        = column(target="ptc", column_name="signal", unit="DN")
    var:   float        = column(target="ptc")                       # column "var"
    resid: np.ndarray   = array_column(target="ptc", column_name="residuals")
    diff:  xr.DataArray = data_array_var(dims=("y", "x"))            # target "diff"
    exptime: float                                                   # no marker: Column, default table

PTCRow(key=img.key, mean=..., var=..., resid=..., diff=..., exptime=30.0)
PTCRow.from_dict(record, key_fields=("det_id", "output"))
```

The same fields with `Annotated`:

```python
from typing import Annotated
from eregion.experimental.results import Column, ArrayColumn, DataArrayVar

    mean:  Annotated[float, Column(target="ptc", column_name="signal", unit="DN")]
    resid: Annotated[np.ndarray, ArrayColumn(target="ptc", column_name="residuals")]
    diff:  Annotated[xr.DataArray, DataArrayVar(dims=("y", "x"))]
    exptime: Annotated[float, Column(unit="s")] = 0.0                # default after '='
```

- The `@task_result` decorator is explicit rather than applied automatically by the base
  class, so that readers, IDEs and type checkers all see an attrs class.
- Both styles produce the same marker object: each field function (`column()`,
  `array_column()`, ...) is a thin wrapper that builds the marker (`Column`, `ArrayColumn`, ...)
  and returns an `attrs.field` holding it in its `metadata`, with any `default=` / `factory=`.
  Everything after the decorator has found a field's marker is shared.
- The decorator declares the field functions as field specifiers (PEP 681,
  `dataclass_transform(field_specifiers=...)`), so type checkers and IDEs understand the
  generated `__init__`.
- A field's marker is looked up in this order: a field function; an `Annotated` marker; the
  class's `type_rules`; `Column` for scalar types; otherwise the unknown-type error. A field that
  uses both a field function and an `Annotated` marker is an error when the class is defined,
  even if the two agree.
- Scalar types that get the default `Column`: `int`, `float`, `str`, `bool`, pint quantities,
  uncertainties values, and their `| None` forms. Lists or tuples of numbers belong in an
  `ArrayColumn`, but are not converted: the task passes a numpy array, with an explicit dtype,
  and a list is an error. Converting would leave the dtype, and later the FITS column type, to
  numpy's guess.
- For `Annotated` markers in modules that use `from __future__ import annotations`, annotations
  are stored as strings; the decorator reads them with
  `typing.get_type_hints(cls, include_extras=True)`. Field functions need no such step.

### 3.2 Markers are combination rules

Every marker, built-in or custom, follows one small interface:

```python
class Marker(Protocol):
    target: str | None
    def validate(self, value) -> None                    # when a TaskResult is created
    def collect(self, field_name, keys, values) -> Any   # at freeze(): this field's piece of its target
    def concat(self, field_name, targets: list) -> Any   # concatenating AggregateTaskResults
```

- Column markers add a column to a DataFrame shared with other fields; every other marker owns
  its whole target. Column markers have `collect(field_name, values)`, which returns their
  columns by name and needs no keys, and no `concat`: the shared DataFrames are concatenated whole, with
  `pd.concat`. Only markers that own their target (subclasses of `TargetMarker`) need `concat`,
  which takes the targets of all the aggregates at once.
- Every target holds one entry per result, so the aggregate keeps a single key `MultiIndex`,
  `agg.key_index`, for all of them. DataFrames use it as their index, and image *i* of a bundle
  belongs to `key_index[i]`. `DataArrayVar` and `DataTreeVar` entries are named after their keys,
  so their `collect` is given the keys; a `DataTree` orders its leaves by path, not by result.
- Custom combination rules: a class may map a type to a rule for its unmarked fields of that
  type (`type_rules = {MyThing: MyThingRule()}`), or a field may carry a custom marker directly.
  The unknown-type error is raised only when neither applies.
- Markers also carry unit and description, which end up in the DataFrame or Dataset for the
  container module to write. Each marker's `validate()` checks a field's value when a result is
  created: its type and, for array markers, declared dims. Units are only recorded for now, not
  checked (see open question 3), except for quantities below.
- Quantities and uncertainties in a `Column` follow the field's annotation, read when the class is
  defined:
  - A quantity annotation (`pint.Quantity`, `pint.Quantity[UFloat]`) needs a `unit=` on the
    marker. Values in any unit that converts to it are accepted; at freeze their magnitudes are
    converted to it and stored as floats, in one column. A plain value in a quantity field, and a
    quantity in a field not annotated as one, are errors.
  - An uncertainty annotation (`UFloat`, `pint.Quantity[UFloat]`) writes two float columns,
    `<column>` and `<column>_err`, of nominal values and standard deviations. Correlations between
    values are not kept. A union that mixes values with and without an uncertainty
    (`float | UFloat`) is an error, and so is one that mixes quantities with other values.
  - Quantity libraries are handled through a small `QuantityType` interface
    (`experimental/result_units.py`); pint is the only one so far, and another library, such as
    `astropy.units`, is added as one more entry in `QUANTITY_TYPES`.
- Target defaults: column markers go to one default DataFrame; `DataArrayVar`, `DataTreeVar` and
  `ImageVar` default to one target per field, named after the field.
- Name checks when the class is defined: each (target, column) pair is unique, and a DataFrame
  target's name is not reused by a marker that owns its target. A column name that matches a
  key field name can only be checked at freeze, since key types are not known in advance.

### 3.3 `ImageVar`

```python
data: Annotated[DetImage, ImageVar(bundle=ImageBundle)]        # ImageBundle is the default
fp:   Annotated[FocalPlaneImage, ImageVar(bundle=FPImageBundle)]
```

The marker uses only two things on the bundle class: `isinstance(value, bundle.image_class)` to
validate and `bundle(values)` to collect. It never refers to `DetImage` itself. Image *i* of the
bundle belongs to the aggregate's `key_index[i]`, so `ImageBundle` does not need to know about
keys.

An image field may be `None`, e.g. for diagnostic images, but then in every result or in none.
The target is then absent: it is still listed in `agg.targets`, so the targets depend only on the
class, and `agg["diag"]` gives `None`. A mixture is an error at freeze, and so is concatenating
aggregates where the target is present in some and absent in others. An empty aggregate has an
empty bundle. `None` is accepted whether or not the annotation says `| None`, as for `Column`.

### 3.4 Keys

- A helper builds a NamedTuple type from a dict of identifying values, cached by field names,
  so the same field names always give the same type.
- `ImageCreator` turns each image's `image_type` dict into a key and stores it on the image
  (for example `DetImage.key`). Later tasks pass it on with `key=img.key`.
- `extend_key(key, output="A1")` returns a key with extra fields, for tasks that produce several
  results per image.
- Opt-in dynamic keys: a class may declare `key_from = ("det_id", "output")`, and its key is then
  built from those fields when the result is created.
  - `key=` is then an error, rather than a key to extend with those fields. Extending
    (`PTCRow(key=img.key, output="A1")` giving `extend_key(img.key, output="A1")`) would suit
    several results per image, but would make the key type depend on how the result was made;
    it can be added later if tasks want it.
  - Key fields are annotated as `str`, `int`, `float`, `complex`, `bool` or a numpy scalar type,
    optionally `| None`, and hold such values. They have no marker: they appear in an aggregate
    only as levels of its key index, not also as columns, since a column and an index level of the
    same name mean different things in `df["det_id"]` and `df.query("det_id == ...")`. Use
    `df.index.get_level_values("det_id")` or `df.reset_index()` to get them as columns.
  - `from_dict` takes neither `key=` nor `key_fields=` for such a class.
  - A subclass inherits `key_from` and may change it, but cannot turn it off.
  - The decorator makes `key` optional for such a class with attrs' `field_transformer` hook,
    not by editing the class's `__annotations__`: on Python 3.14 annotations are computed lazily
    and that dict is only a cache, which `annotationlib` bypasses. Type checkers still see `key`
    as required for these classes.

### 3.5 Collector and aggregate

- `TaskResultCollector` holds `TaskResult`s of one class in the order they arrived; `add()` and
  `+=` are cheap. Every key must be the same NamedTuple type.
- `collector.freeze()` builds the `AggregateTaskResult` and consumes the collector (it is emptied,
  and adding to it afterwards is an error).
- Only scalar `Column` values are copied, into column arrays. Arrays and images are referenced,
  not copied: `ArrayColumn` cells point at the original arrays, Datasets reuse the DataArrays'
  buffers, and bundles hold the original images. Consuming the collector stops anyone from
  editing results whose data now belongs to a frozen aggregate.
- `DataArrayVar` targets are assembled with `xr.merge(..., join="exact")`, so results whose
  dimension sizes or coordinates differ raise an error instead of being padded with NaN.
  - `join="exact"` compares coordinates only where both arrays have them, so an array with no
    coordinate on a dimension would silently take another's. A dimension must therefore have a
    coordinate in every result or in none. Without coordinates, arrays are lined up by position,
    which is right when they really are on one grid (e.g. master bias per output in its own pixel
    frame). Arrays whose coordinates differ, e.g. outputs carrying their absolute detector
    positions, are not on one grid and belong in a `DataTreeVar`, whose nodes are never aligned.
  - Each variable is a shallow copy of the result's array, so data is shared but the key `attrs`
    are not added to the result's own array. Merging uses `combine_attrs="override"`, which keeps
    each variable's `attrs`; `"drop"` would drop those too.
  - Scalar coordinates that differ between results (e.g. each array carrying its `exptime`) are a
    merge conflict, and an error.
- `DataTreeVar` holds a `DataArray`, stored as a variable named after the field, or a `Dataset`,
  stored as the node's own (e.g. a reference light spectrum with wavelength and counts).
- `agg.target_names("diff")` maps each key to its variable name or node path, as a `pd.Series`
  indexed by `key_index`, so selecting by key never parses a name:
  `agg["diff"][agg.target_names("diff").loc[("A", 1)]]`. The names are rendered from the keys,
  not read from the target.
- `DataArrayVar` and `DataTreeVar` may be `None` in every result or in none, as for `ImageVar`.
  They accept only xarray objects: a plain `ndarray` is an error, so the task states its dims.
  Accepting an `ndarray` with the marker's `dims` could be added later as an opt-in.
- Key material in `attrs`: one attribute per key field (e.g. `key.det_id = "A"`,
  `key.output = 1`) plus `key_fields = ["det_id", "output", ...]` for their order. Storing each
  field separately keeps its type (an `int` comes back as an `int`); the key type is rebuilt from
  `key_fields` with the key helper.
- Errors raised at freeze for these two markers: a key value containing `/` (reserved in
  netCDF-4 and `DataTree`); two keys rendering to the same name (values may contain `|`, and
  truncated floats may coincide); a repeated key; `None` or `bool` key values, which netCDF
  attributes cannot hold, until an encoding is needed.
- Names are rendered by one small function (`str()` of each value), so the format can change
  later without affecting anything that selects by key.
- `AggregateTaskResult.concat([agg1, agg2, ...])` concatenates aggregates (lazy batches) in one
  step, like `pd.concat`, rather than joining them two at a time, which would copy the columns
  built up so far once per batch.
- Freezing an empty collector gives empty targets: DataFrames with the right columns, and empty
  Datasets and DataTrees. Its key type is unknown, so the DataFrames have one unnamed index level,
  and `concat` skips empty aggregates.
- `params`, `upstream` and `timestamp` belong to the aggregate (once per flow node), not to each
  `TaskResult`.
- DataFrame targets have the key as a `MultiIndex` (`pd.MultiIndex.from_tuples(keys,
  names=KeyType._fields)`):
  - A one-field key still gives a one-level `MultiIndex`, so code downstream has no special case.
  - Insertion order is kept; sorting is left to callers. Lookups on an unsorted index are slower
    and may raise pandas' `PerformanceWarning`.
  - Some pandas operations, such as `unstack()`, refuse repeated index entries.

### 3.6 Accessing an aggregate

- Targets are looked up by name: `agg["ptc"]`, `agg["diff"]`; `agg.targets` lists each name and
  its kind. This replaces a single `as_dataframe()` / `as_dataset()`.
- Flow references need no new syntax: `flow.node.ptc` resolves to that DataFrame, and
  `flow.node.ptc('det_id == "A"')` filters it with `DataFrame.query`, which can refer to
  `MultiIndex` level names.
- The dry run lists a node's targets from its markers without running anything.
- Where an aggregate came from is told at runtime by `agg.result_class`, which its repr shows
  (`AggregateTaskResult(PTCRow, 3 results, targets=[...])`) and its errors name.
  - `AggregateTaskResult` (and `TaskResultCollector`) may become generic on the result class,
    `AggregateTaskResult[PTCRow]`, when the flow runner (step 9) needs task signatures annotated.
    This is for readers and type checkers only: it does not type `agg["ptc"]`, and nothing
    records the parameter at runtime.
  - No dynamic subclasses per result class (e.g. `AggregatedPTCRow`): they would need their own
    pickling support, as the key types do, could clash by name or identity across modules and
    reloads, and would be invisible to IDEs, type checkers and the API docs, for little more than
    a class name in tracebacks.
  - Follow-up: the `KeyError` for an unknown target does not yet name the result class.

### 3.7 `from_dict()`

- `TaskResult.from_dict(d, key=...)` or `from_dict(d, key_fields=(...))`, which builds the key
  from those entries of the dict, in that order. Exactly one of the two is given. Key entries go
  to the key only, so a key field that is also the name of a field is an error (freezing would
  reject that column anyway).
- Strict by default: an entry that matches no field raises an error naming the entry and listing
  the fields; `ignore_extra=True` allows dicts that knowingly carry more. Missing entries fall
  back to field defaults; required fields with no entry are an error that names all of them.
- Errors about the dict's entries are `TypeError`s, as for wrong arguments to a call; a missing
  key entry is a `KeyError`. Values are not converted, and are checked by the fields' markers as
  in the constructor.
- Plain `TaskResult(key=k, **d)` still works when the names match exactly; `from_dict()` exists
  for key extraction and clearer errors.

### 3.8 Saving

- Saving goes through the container module: an aggregate hands over its DataFrames, Datasets and
  bundles, and the container writes them.
- FITS tables: `df.reset_index()` turns the index levels into columns. The level names are
  recorded in the file (for example in a header card) so that loading can call
  `set_index(names)` and rebuild the same key type.
- Image bundles are written with the existing netCDF writer, as today.

### 3.9 Experimental module and migration

- Module: `eregion/experimental/results.py`. Tasks on the new design import from it, so every
  import line shows that it is experimental.
- `ExperimentalWarning`, a subclass of `UserWarning` (shown by default, unlike
  `DeprecationWarning`), is emitted at the module's top level, so it fires once per process. One
  `filterwarnings` line in the pytest config keeps the test suite quiet; a dedicated test checks
  the warning is raised.
- The two places in the framework that handle both designs, the class check in
  `Task.__init_subclass__` and the flow runner, import the old class under another name (for
  example `OldTaskResult`). Task code imports only the class it uses.
- At the end of the migration the classes move to their final module, and both
  `eregion.datamodels.results` and `eregion.experimental.results` keep old imports working
  through a module-level `__getattr__` (PEP 562) that emits a `DeprecationWarning`.

### 3.10 Flow runner

- Accept the new `TaskResult` classes as a task's `task_result`.
- Collect what `run()` / `lazy_run()` yield or return into a `TaskResultCollector`, and freeze it.
- Lazy flows freeze each batch so downstream nodes can use it, and join batches into the
  accumulated aggregate.

## 4. Open questions

1. **Lists and dicts whose content varies.** No real case has been found that does not fit the
   markers above. An `ObjectColumn` (an unchecked object column) could be added if one appears;
   a bag of settings shared by all results belongs in the aggregate's `params`.
2. **Building a frozen `TaskResult` gradually.** Because results are frozen, a task cannot fill
   in fields one at a time. A convenience builder or context manager that collects values and
   creates the result at the end could be added later, if building results turns out to be
   awkward in practice.
3. **Checking units.** A facility for checking that a field's value has the units its marker
   declares is needed, but it must not depend on pint alone: many tasks may want to use
   `astropy.units`. A more general facility is needed later, one that translates units and
   dimensions between libraries. Until then markers record their `unit` without checking it,
   except that a `Column` of quantities converts each value to its `unit`, through the library of
   the value (see 3.2).
   - Follow-up: a marker's `unit` is a plain string that only the value's library parses, and only
     when the first value is validated, so a misspelt unit goes unnoticed until then (and forever
     on a plain `float` field). The string is also written in that library's spelling (pint's
     `electron` and `**`, astropy's `e-` and `^`), and `attrs["units"]` does not say which. A
     `QuantityType.parse_unit(unit)` called when the class is defined would catch misspelt units
     early, and recording the quantity type's name next to each unit would let the container
     module translate it to FITS for any library.

## 5. Implementation steps

Each step adds new code alongside the old and is reviewed on its own. Existing behaviour does
not change until step 9.

1. Done (`trr-01-experimental-keys`). Key helpers: build and cache NamedTuple types,
   `extend_key()`. No new dependencies.
2. Done (`trr-02-taskresult-base`). Experimental module: `ExperimentalWarning`, the `TaskResult` base and the `@task_result`
   decorator; adds `attrs` to `pyproject.toml` and the pytest warning filter.
3. Done (`trr-03-markers`). Marker interface with `Column` and `ArrayColumn` (`target=`, `column_name=`), the
   unknown-type error and class-level `type_rules`.
4. Done (`trr-04-collector`). `TaskResultCollector` and `AggregateTaskResult` with DataFrame targets and the key
   `MultiIndex`; concatenating aggregates; quantity and uncertainty columns.
5. Done (`trr-05-from-dict`). `from_dict()`.
6. Done (`trr-06-imagevar`). `ImageVar`.
7. Done (`trr-07-xarray`). `DataArrayVar` and `DataTreeVar`, with key names and key `attrs`.
8. Done (`trr-08-key-from`). Opt-in `key_from`.
9. Flow runner support for the new classes, kept to a minimal diff; the generic parameter on
   `AggregateTaskResult` if task signatures need it (see 3.6).
10. `ImageCreator` attaches a key to each image.
11. Migrate the first task (`NoisePSD`, whose `AtomicNoiseResult` is already close), then the
    others one at a time.

The binary container module (writing DataFrames and Datasets to FITS) is separate work.

### 5.1 Follow-ups

Smaller things noticed along the way, not yet done. Those already described above are only
pointed to.

- Unit strings: parse them when the class is defined, and record their library (open question 3).
- The `KeyError` for an unknown target does not name the result class (3.6).
- `DataArrayVar` could accept a plain `ndarray` with the marker's `dims`, as an opt-in (3.5).
- The error for an `ArrayColumn` given a list could suggest `np.asarray(value, dtype=...)`.
- Scalar coordinates that differ between `DataArrayVar` results fail with "the arrays do not
  share one grid", which misdescribes them; whether they should be an error, dropped, or moved to
  `attrs` needs deciding once real tasks use `DataArrayVar`.
- The decorator could check that an `ImageVar` field's annotation is the bundle's `image_class`.
- Complex key values are accepted, but netCDF attributes may not hold them; xarray targets reject
  `None` and `bool` key values for that reason, and may need to reject complex ones once the
  container module writes files.
- Forward references: `_find_markers` evaluates every annotation with `typing.get_type_hints`, so
  a field annotated with a class defined later in its module raises `NameError` when the class is
  decorated (Python 3.13 and 3.14).
- `key_from` must be assigned without an annotation; `key_from: tuple = (...)` would make it an
  attrs field. Documented, not enforced.
- Targets are handed out as they are stored: DataFrames, bundles, Datasets and DataTrees can be
  changed in place through `agg[...]`.
- Two `UFloat`s with equal values, made separately, are not equal, so neither are results holding
  them. This predates the redesign.
- Python 3.14: `pyproject.toml` caps `requires-python` below 3.14, a limit that predates the
  redesign. The experimental tests pass on Python 3.14.10; lifting the cap is separate work off
  `main`.

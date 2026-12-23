"""
Markers that decide how the fields of TaskResults are combined into an aggregate.

A marker is attached to a field in either of two ways, which give the same result:

    mean: float = column(target="ptc")                       # a field function, like dataclasses.field
    mean: Annotated[float, Column(target="ptc")]             # an Annotated annotation

A field of a scalar type with no marker is a `Column`. A `Column` annotated as a quantity, e.g.
``pint.Quantity``, needs a ``unit=`` and stores magnitudes in that unit; one annotated with an
uncertainty, ``UFloat`` or ``pint.Quantity[UFloat]``, also writes a ``<column>_err`` column. An
`ImageVar` gathers images into an image bundle of their own, a `DataArrayVar` arrays into an xarray
Dataset, and a `DataTreeVar` arrays or Datasets into an xarray DataTree. See the design notes in
docs/design/task_result_redesign.md.
"""
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import attrs
import numpy as np
import xarray as xr
from uncertainties import UFloat

from eregion.datamodels.image import ImageBundle

from .result_units import QUANTITY_TYPES, QuantityType, quantity_type_for_value

# Key under which a field function stores its marker in the attrs field's metadata
MARKER_KEY = "eregion_marker"

# Name of the DataFrame that column markers write to when they name no target
DEFAULT_TABLE = "table"

# Types of the values a Column stores, and of the magnitudes of the quantities it holds
PLAIN_SCALAR_TYPES = (int, float, complex, str, bool, np.generic, UFloat)

# Types whose fields are a Column when they carry no marker
SCALAR_TYPES = PLAIN_SCALAR_TYPES + tuple(qt.cls for qt in QUANTITY_TYPES)

# Suffix of the column that holds the uncertainties of a Column
ERR_SUFFIX = "_err"


@attrs.frozen(kw_only=True)
class Marker(ABC):
    """
    Base class for markers: how one field of a TaskResult is checked, compared and combined.
    Subclasses must implement `validate`, even if only to accept every value.

    :param target: str | None
        Name of the part of the aggregate the field goes to; None for the marker's default.
    """
    target: str | None = None

    @abstractmethod
    def validate(self, name: str, value: Any) -> None:
        """
        Check a field's value when a TaskResult is created; raise if it is not acceptable.
        :param name: str
            Name of the field, for error messages.
        :param value: Any
            The value the field was given.
        """

    def equal(self, a: Any, b: Any) -> bool:
        """
        Compare two values of the field, for TaskResult equality.
        :return: bool
        """
        return bool(a == b)


@attrs.frozen(kw_only=True)
class ColumnMarker(Marker):
    """
    Base class for markers that add a column to a DataFrame, which other fields may share.

    :param column_name: str | None
        Name of the column; None for the field's own name.
    :param unit: str | None
        Unit of the column's values, for the container module to record.
    :param description: str | None
        Description of the column, for the container module to record.
    """
    column_name: str | None = None
    unit: str | None = None
    description: str | None = None

    def table(self) -> str:
        """:return: str, name of the DataFrame this marker writes to."""
        return self.target or DEFAULT_TABLE

    def column(self, field_name: str) -> str:
        """:return: str, name of the column this marker writes for the field `field_name`."""
        return self.column_name or field_name

    def columns(self, field_name: str) -> list[str]:
        """:return: list[str], names of all the columns this marker writes for the field `field_name`."""
        return [self.column(field_name)]

    @abstractmethod
    def collect(self, field_name: str, values: list) -> dict[str, Any]:
        """
        Build this marker's columns from the values of one field, one value per TaskResult.
        :param field_name: str
            Name of the field.
        :param values: list
            The field's values, in the order of the results.
        :return: dict[str, Any]
            Each column's values, as an array or list, by name, in the order of `columns`.
        """


@attrs.frozen(kw_only=True)
class Column(ColumnMarker):
    """
    A scalar, stored as a DataFrame column with one row per TaskResult.

    `quantity` and `uncertain` are set by `@task_result` from the field's annotation, not by hand.

    :param quantity: QuantityType | None
        The quantity type of the field's values, or None if they are not quantities. Quantities
        are stored as their magnitudes in `unit`.
    :param uncertain: bool
        Whether the field's values (or their magnitudes) carry an uncertainty, as UFloat values. If
        so, their nominal values and standard deviations are stored in two columns.
    """
    quantity: QuantityType | None = None
    uncertain: bool = False

    def columns(self, field_name: str) -> list[str]:
        name = self.column(field_name)
        return [name, name + ERR_SUFFIX] if self.uncertain else [name]

    def validate(self, name: str, value: Any) -> None:
        if value is None:
            return
        magnitude = value
        if self.quantity is not None:
            if not isinstance(value, self.quantity.cls):
                raise TypeError(f"'{name}' is a Column of {self.quantity.cls.__name__}, "
                                f"got {type(value).__name__}: {value!r}")
            if not self.quantity.is_compatible(value, self.unit):
                raise ValueError(f"'{name}' must have units that convert to {self.unit!r}, got {value!r}")
            magnitude = self.quantity.magnitude(value)
        elif quantity_type_for_value(value) is not None:
            raise TypeError(f"'{name}' is not annotated as a quantity, so it cannot hold {value!r}")
        if not (isinstance(magnitude, PLAIN_SCALAR_TYPES) and np.ndim(magnitude) == 0):
            raise TypeError(f"'{name}' is a Column, so it must hold a scalar, "
                            f"got {type(value).__name__}: {value!r}")
        if isinstance(magnitude, UFloat) != self.uncertain:
            needs = "must" if self.uncertain else "cannot"
            raise TypeError(f"'{name}' {needs} hold a value with an uncertainty (UFloat), got {value!r}")

    def collect(self, field_name: str, values: list) -> dict[str, Any]:
        names = self.columns(field_name)
        if self.quantity is not None:
            values = [None if v is None else self.quantity.magnitude_in(v, self.unit) for v in values]
        if self.uncertain:
            return {names[0]: np.array([np.nan if v is None else v.nominal_value for v in values]),
                    names[1]: np.array([np.nan if v is None else v.std_dev for v in values])}
        if self.quantity is not None:
            return {names[0]: np.array([np.nan if v is None else v for v in values], dtype=float)}
        # A list, so that pandas picks the column's dtype, e.g. float64 with None as NaN
        return {names[0]: list(values)}


@attrs.frozen(kw_only=True)
class ArrayColumn(ColumnMarker):
    """An array, stored in a DataFrame column holding one array per TaskResult."""

    def validate(self, name: str, value: Any) -> None:
        if value is not None and not isinstance(value, np.ndarray):
            raise TypeError(f"'{name}' is an ArrayColumn, so it must hold a numpy array, "
                            f"got {type(value).__name__}")

    def equal(self, a: Any, b: Any) -> bool:
        return np.array_equal(a, b)

    def collect(self, field_name: str, values: list) -> dict[str, np.ndarray]:
        # Filled one cell at a time, so that each cell holds the original array: numpy would
        # otherwise try to stack arrays of equal length into one
        cells = np.empty(len(values), dtype=object)
        for i, value in enumerate(values):
            cells[i] = value
        return {self.column(field_name): cells}


def column(*, target: str | None = None, column_name: str | None = None, unit: str | None = None,
           description: str | None = None, default: Any = attrs.NOTHING, factory: Any = None) -> Any:
    """
    Declare a field as a `Column`, e.g. ``mean: float = column(target="ptc", unit="DN")``.

    The marker arguments are those of `Column`; `default` and `factory` are those of `attrs.field`.
    """
    marker = Column(target=target, column_name=column_name, unit=unit, description=description)
    return attrs.field(default=default, factory=factory, metadata={MARKER_KEY: marker})


def array_column(*, target: str | None = None, column_name: str | None = None, unit: str | None = None,
                 description: str | None = None, default: Any = attrs.NOTHING, factory: Any = None) -> Any:
    """
    Declare a field as an `ArrayColumn`, e.g. ``resid: np.ndarray = array_column(target="ptc")``.

    The marker arguments are those of `ArrayColumn`; `default` and `factory` are those of
    `attrs.field`.
    """
    marker = ArrayColumn(target=target, column_name=column_name, unit=unit, description=description)
    return attrs.field(default=default, factory=factory, metadata={MARKER_KEY: marker})


@attrs.frozen(kw_only=True)
class TargetMarker(Marker):
    """
    Base class for markers that write a whole target of their own, which no other field shares.

    Every target holds one entry per result, in the order of the aggregate's keys, or is absent.
    """
    # Kind of target, as listed by AggregateTaskResult.targets
    kind: ClassVar[str]

    def target_name(self, field_name: str) -> str:
        """:return: str, name of the target this marker writes for the field `field_name`."""
        return self.target or field_name

    @abstractmethod
    def collect(self, field_name: str, keys: list[tuple], values: list) -> Any:
        """
        Build this marker's target from the values of one field, one value per TaskResult.
        :param field_name: str
            Name of the field, for error messages.
        :param keys: list[tuple]
            The results' keys, in the order of the results.
        :param values: list
            The field's values, in the order of the results.
        :return: Any
            The target, or None if it is absent.
        """

    @abstractmethod
    def concat(self, field_name: str, targets: list) -> Any:
        """
        Concatenate the targets this marker built for several non-empty aggregates, in order.
        :param field_name: str
            Name of the field, for error messages.
        :param targets: list
            The targets, each as built by `collect`.
        :return: Any
            The combined target, or None if it is absent.
        """

    def _all_present(self, field_name: str, values: list, noun: str) -> bool:
        """
        Check that a field holds a value in every result or in none.
        :param noun: str
            What the field holds, for error messages, e.g. "an image".
        :return: bool
            True if every value is present (or there are none), False if every value is None.
        """
        present = sum(value is not None for value in values)
        if values and present == 0:
            return False
        if present != len(values):
            raise ValueError(f"'{field_name}' holds {noun} in {present} of {len(values)} results; a "
                             f"{type(self).__name__} field must hold one in all of them or in none")
        return True

    def _all_targets_present(self, field_name: str, targets: list, plural: str) -> bool:
        """
        Check that a target is present in every aggregate being concatenated, or in none.
        :param plural: str
            What the field holds, for error messages, e.g. "images".
        :return: bool
            True if every target is present, False if every one is absent.
        """
        absent = sum(target is None for target in targets)
        if absent == len(targets):
            return False
        if absent:
            raise ValueError(f"'{field_name}' holds {plural} in some aggregates and not in others")
        return True


@attrs.frozen(kw_only=True)
class ImageVar(TargetMarker):
    """
    An image, gathered into an image bundle with one image per TaskResult.

    The field may be None, e.g. for diagnostic images, but then it must be None in every result:
    the target is then absent, and the aggregate gives None for it.

    :param bundle: type
        The image bundle class to gather the images in. Its `image_class` is the class the field's
        values must have.
    """
    kind: ClassVar[str] = "images"
    bundle: type = ImageBundle

    def validate(self, name: str, value: Any) -> None:
        if value is not None and not isinstance(value, self.bundle.image_class):
            raise TypeError(f"'{name}' is an ImageVar of {self.bundle.__name__}, so it must hold a "
                            f"{self.bundle.image_class.__name__}, got {type(value).__name__}")

    def collect(self, field_name: str, keys: list[tuple], values: list) -> Any:
        if not self._all_present(field_name, values, "an image"):
            return None
        return self.bundle(list(values))

    def concat(self, field_name: str, targets: list) -> Any:
        if not self._all_targets_present(field_name, targets, "images"):
            return None
        return self.bundle([image for bundle in targets for image in bundle])


def image_var(*, bundle: type = ImageBundle, target: str | None = None, default: Any = attrs.NOTHING,
              factory: Any = None) -> Any:
    """
    Declare a field as an `ImageVar`, e.g. ``diag: DetImage | None = image_var(default=None)``.

    The marker arguments are those of `ImageVar`; `default` and `factory` are those of `attrs.field`.
    """
    marker = ImageVar(target=target, bundle=bundle)
    return attrs.field(default=default, factory=factory, metadata={MARKER_KEY: marker})


@attrs.frozen(kw_only=True)
class DataArrayVar(TargetMarker):
    """
    An array with the same dims in every result, gathered into an xarray Dataset with one variable
    per TaskResult. A variable is named after its key, the key's values joined with '|' (e.g.
    'A|1|30.0'); the name is only a label, and the key itself is in the variable's attrs (see
    `key_attrs`). Use `AggregateTaskResult.target_names` to find a key's variable.

    All the arrays must lie on one grid: the same sizes, equal coordinates where they have them,
    and a dimension must have a coordinate in every result or in none. As for `ImageVar`, the
    field may be None, but then in every result.

    :param dims: tuple[str, ...] | None
        The dims every array must have, in order; None not to check them.
    :param unit: str | None
        Unit of the arrays' values, recorded as each variable's ``units`` attribute.
    :param description: str | None
        Description of the arrays, recorded as each variable's ``description`` attribute.
    """
    kind: ClassVar[str] = "dataset"
    dims: tuple[str, ...] | None = attrs.field(default=None, converter=attrs.converters.optional(tuple))
    unit: str | None = None
    description: str | None = None

    def key_name(self, key: tuple) -> str:
        """:return: str, name of the variable for the result with this key."""
        return "|".join(str(value) for value in key)

    def validate(self, name: str, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, xr.DataArray):
            raise TypeError(f"'{name}' is a DataArrayVar, so it must hold an xarray DataArray, "
                            f"got {type(value).__name__}")
        if self.dims is not None and value.dims != self.dims:
            raise ValueError(f"'{name}' must have dims {self.dims}, got {value.dims}")

    def collect(self, field_name: str, keys: list[tuple], values: list) -> Any:
        if not self._all_present(field_name, values, "an array"):
            return None
        _check_key_values(field_name, keys)
        names = [self.key_name(key) for key in keys]
        _check_unique_names(field_name, keys, names)
        _check_same_coordinate_dims(field_name, values)
        extra = {"units": self.unit, "description": self.description}
        parts = []
        for key, name, value in zip(keys, names, values):
            # A shallow copy shares the array's data but not its attrs, so the result is unchanged
            variable = value.copy(deep=False).rename(name)
            variable.attrs = {**value.attrs, **key_attrs(key),
                              **{attr: text for attr, text in extra.items() if text is not None}}
            parts.append(variable.to_dataset())
        return _merge_exact(field_name, parts)

    def concat(self, field_name: str, targets: list) -> Any:
        if not self._all_targets_present(field_name, targets, "arrays"):
            return None
        _check_names_in_one_target(field_name, [list(dataset.data_vars) for dataset in targets])
        _check_same_coordinate_dims(field_name, targets)
        return _merge_exact(field_name, targets)


def data_array_var(*, dims: tuple[str, ...] | None = None, target: str | None = None, unit: str | None = None,
                   description: str | None = None, default: Any = attrs.NOTHING, factory: Any = None) -> Any:
    """
    Declare a field as a `DataArrayVar`, e.g. ``master: xr.DataArray = data_array_var(dims=("y", "x"))``.

    The marker arguments are those of `DataArrayVar`; `default` and `factory` are those of
    `attrs.field`.
    """
    marker = DataArrayVar(target=target, dims=dims, unit=unit, description=description)
    return attrs.field(default=default, factory=factory, metadata={MARKER_KEY: marker})


@attrs.frozen(kw_only=True)
class DataTreeVar(TargetMarker):
    """
    An array or Dataset that may differ in shape between results, with its own coordinates (e.g.
    a spectrum), gathered into an xarray DataTree with one node per TaskResult. A node's path has
    one level per key field (e.g. '/A/1/30.0'); the path is only a label, and the key itself is in
    the node's attrs (see `key_attrs`). Use `AggregateTaskResult.target_names` to find a key's node.

    A DataArray is stored in its node as a variable named after the field; a Dataset is stored as
    the node's own Dataset. Nodes are independent, so their coordinates are never compared. As for
    `ImageVar`, the field may be None, but then in every result.

    :param description: str | None
        Description of the field, recorded as each node's ``description`` attribute.
    """
    kind: ClassVar[str] = "datatree"
    description: str | None = None

    def key_name(self, key: tuple) -> str:
        """:return: str, path of the node for the result with this key."""
        return "/" + "/".join(str(value) for value in key)

    def validate(self, name: str, value: Any) -> None:
        if value is not None and not isinstance(value, (xr.DataArray, xr.Dataset)):
            raise TypeError(f"'{name}' is a DataTreeVar, so it must hold an xarray DataArray or Dataset, "
                            f"got {type(value).__name__}")

    def collect(self, field_name: str, keys: list[tuple], values: list) -> Any:
        if not self._all_present(field_name, values, "an array"):
            return None
        _check_key_values(field_name, keys, allow_empty=False)
        paths = [self.key_name(key) for key in keys]
        _check_unique_names(field_name, keys, paths)
        extra = {} if self.description is None else {"description": self.description}
        nodes = {}
        for key, path, value in zip(keys, paths, values):
            # Both share the value's data but not its attrs, so the result is unchanged
            if isinstance(value, xr.DataArray):
                node = value.to_dataset(name=field_name)
            else:
                node = value.copy(deep=False)
            node.attrs = {**node.attrs, **key_attrs(key), **extra}
            nodes[path] = node
        return xr.DataTree.from_dict(nodes)

    def concat(self, field_name: str, targets: list) -> Any:
        if not self._all_targets_present(field_name, targets, "arrays"):
            return None
        leaves = [{leaf.path: leaf.to_dataset(inherit=False) for leaf in tree.leaves} for tree in targets]
        _check_names_in_one_target(field_name, [list(tree_leaves) for tree_leaves in leaves])
        nodes = {path: node for tree_leaves in leaves for path, node in tree_leaves.items()}
        return xr.DataTree.from_dict(nodes)


def data_tree_var(*, target: str | None = None, description: str | None = None, default: Any = attrs.NOTHING,
                  factory: Any = None) -> Any:
    """
    Declare a field as a `DataTreeVar`, e.g. ``spectrum: xr.Dataset = data_tree_var()``.

    The marker arguments are those of `DataTreeVar`; `default` and `factory` are those of
    `attrs.field`.
    """
    marker = DataTreeVar(target=target, description=description)
    return attrs.field(default=default, factory=factory, metadata={MARKER_KEY: marker})


def key_attrs(key: tuple) -> dict[str, Any]:
    """
    The attrs that record a key on an xarray variable or DataTree node: ``key.<field>`` for each
    key field, keeping its value's type, and ``key_fields`` for their order. The key type can be
    rebuilt from ``key_fields`` with `result_keys.key_type`.
    :param key: tuple
        The key.
    :return: dict[str, Any]
    """
    return {f"key.{name}": value for name, value in zip(key._fields, key)} | {"key_fields": list(key._fields)}


def _check_key_values(field_name: str, keys: list[tuple], allow_empty: bool = True) -> None:
    """Check that every key value can be used in an xarray name and stored in netCDF attrs."""
    for key in keys:
        for name, value in zip(key._fields, key):
            if value is None or isinstance(value, (bool, np.bool_)):
                problem = f"is {value!r}; netCDF attributes cannot hold None or bool values"
            elif "/" in str(value):
                problem = f"is {value!r}, which contains '/', reserved in netCDF-4 and DataTree names"
            elif not allow_empty and str(value) == "":
                problem = "is empty, which would give an empty node name"
            else:
                continue
            raise ValueError(f"'{field_name}': key field '{name}' of key {key} {problem}")


def _check_unique_names(field_name: str, keys: list[tuple], names: list[str]) -> None:
    """Check that no two keys give the same name, as repeated keys or keys that render alike do."""
    seen = {}
    for key, name in zip(keys, names):
        if name in seen:
            raise ValueError(f"'{field_name}': keys {seen[name]} and {key} give the same name {name!r}")
        seen[name] = key


def _check_names_in_one_target(field_name: str, name_lists: list[list[str]]) -> None:
    """Check that no name is in more than one of the targets being concatenated."""
    seen, repeated = set(), []
    for names in name_lists:
        for name in names:
            if name in seen:
                repeated.append(name)
            seen.add(name)
    if repeated:
        raise ValueError(f"'{field_name}': the names {repeated} are in more than one aggregate")


def _check_same_coordinate_dims(field_name: str, arrays: list) -> None:
    """
    Check that the same dimensions have a coordinate in every array or Dataset. Merging with
    join="exact" compares coordinates only where both sides have them, so without this an array
    with no coordinate would silently take another's.
    """
    if not arrays:
        return
    first = _indexed_dims(arrays[0])
    for array in arrays[1:]:
        differing = first ^ _indexed_dims(array)
        if differing:
            raise ValueError(f"'{field_name}' has a coordinate on dimension '{sorted(differing)[0]}' in some "
                             f"results and not in others; give it in all of them or in none")


def _indexed_dims(array: xr.DataArray | xr.Dataset) -> set[str]:
    """:return: set[str], the dimensions of an array or Dataset that have a coordinate."""
    return {dim for dim in array.dims if dim in array.indexes}


def _merge_exact(field_name: str, datasets: list[xr.Dataset]) -> xr.Dataset:
    """Merge Datasets whose variables must lie on one grid, without copying their data."""
    try:
        # "override" keeps each variable's own attrs; the Datasets themselves have none
        return xr.merge(datasets, join="exact", combine_attrs="override")
    except (xr.AlignmentError, xr.MergeError) as error:
        raise ValueError(f"'{field_name}': the arrays do not share one grid: {error}") from error

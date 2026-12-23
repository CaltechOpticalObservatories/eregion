"""
The redesigned TaskResult: one result of a task, identified by a key.

A `TaskResult` holds a single result, such as one row of a PTC table or one bias-subtracted
image, rather than the whole output of a task run. Each task defines a subclass with typed fields
and decorates it with `@task_result`; results are frozen once created. Each field has a marker
(see result_markers) that decides how it is checked and combined. A `TaskResultCollector` gathers
the results of a task, and freezes them into an `AggregateTaskResult` holding the combined tables.
See the design notes in docs/design/task_result_redesign.md.
"""
import copy
import types
from collections.abc import Iterable, Mapping, Sequence
from typing import (Annotated, Any, ClassVar, Self, Union, dataclass_transform, get_args, get_origin,
                    get_type_hints)

import attrs
import numpy as np
import pandas as pd
from uncertainties import UFloat

from .result_keys import is_named_tuple, make_key
from .result_markers import (MARKER_KEY, SCALAR_TYPES, Column, ColumnMarker, DataArrayVar, DataTreeVar,
                             Marker, TargetMarker, array_column, column, data_array_var, data_tree_var,
                             image_var)
from .result_units import quantity_type_for_hint


# Types of the values of key_from fields
KEY_VALUE_TYPES = (str, int, float, complex, bool, np.generic)


def _check_key(instance: Any, attribute: attrs.Attribute, value: Any) -> None:
    if not is_named_tuple(value):
        raise TypeError(f"'{attribute.name}' must be a NamedTuple key (see "
                        f"eregion.experimental.result_keys), got {type(value).__name__}: {value!r}")


@attrs.define(kw_only=True, frozen=True, eq=False)
class TaskResult:
    """
    Base class for one result of a task.

    Subclasses declare their fields as class annotations and are decorated with `@task_result`,
    which makes them attrs classes: every field is a keyword argument of the constructor, and the
    result cannot be changed once created. Every field gets a marker (see result_markers), which
    checks its value when the result is created.

    Results compare equal when they are of the same class and have equal keys and fields, each
    field compared by its marker. They are not hashable, since fields may hold arrays.

    A subclass may instead build its key from some of its own fields, by assigning (without an
    annotation) e.g. ``key_from = ("det_id", "output")``. The key is then not passed to the
    constructor. These key fields hold plain scalars, have no marker, and appear in an aggregate
    only as levels of its key index.

    :param key: tuple
        The NamedTuple identifying this result, e.g. made with
        `eregion.experimental.result_keys.make_key`.
    """
    key: tuple = attrs.field(validator=_check_key)

    # Names of the fields to build the key from, in order; None to have the key passed in
    key_from: ClassVar[tuple[str, ...] | None] = None

    # Markers for fields of types with no marker of their own, e.g. {MyThing: MyThingMarker()}
    type_rules: ClassVar[dict[type, Marker]] = {}
    # Each field's marker, by field name; filled in by @task_result
    _markers: ClassVar[dict[str, Marker]] = {}

    def __attrs_post_init__(self) -> None:
        if self.key_from is not None:
            if self.key is not None:
                raise TypeError(f"{type(self).__name__} builds its key from {self.key_from}, so key= "
                                f"must not be given")
            for name in self.key_from:
                value = getattr(self, name)
                if value is not None and not isinstance(value, KEY_VALUE_TYPES):
                    raise TypeError(f"'{name}' is a key field, so it must hold a str, int, float, complex, "
                                    f"bool or numpy scalar, got {type(value).__name__}: {value!r}")
            # The result is frozen, so the built key is set as attrs does in its own __init__
            object.__setattr__(self, "key", make_key({name: getattr(self, name) for name in self.key_from}))
        for name, marker in self._markers.items():
            marker.validate(name, getattr(self, name))

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return (type(self.key) is type(other.key) and self.key == other.key
                and all(marker.equal(getattr(self, name), getattr(other, name))
                        for name, marker in self._markers.items()))

    __hash__ = None

    @classmethod
    def from_dict(cls, values: Mapping[str, Any], *, key: tuple | None = None,
                  key_fields: Sequence[str] | None = None, ignore_extra: bool = False) -> Self:
        """
        Make a result from a dict of field values, matched by field name (not by column name).
        Values are checked by the fields' markers, as by the constructor.
        :param values: Mapping[str, Any]
            The field values by field name; with `key_fields`, also the key's values. It is not
            modified.
        :param key: tuple | None
            The result's key. Give exactly one of `key` and `key_fields`, unless the class sets
            `key_from`: then give neither, as the key is built from those fields.
        :param key_fields: Sequence[str] | None
            The entries of `values` to make the key from, in the key's order. They go to the key
            only, so none may be the name of a field.
        :param ignore_extra: bool
            Drop entries that match no field, instead of raising.
        :return: TaskResult
            A result of this class.
        """
        if cls.key_from is not None:
            if key is not None or key_fields is not None:
                raise TypeError(f"{cls.__name__} builds its key from {cls.key_from}, so from_dict takes "
                                f"neither key= nor key_fields=")
        elif (key is None) == (key_fields is None):
            raise TypeError("from_dict needs exactly one of key= and key_fields=")
        fields = {field.name: field for field in attrs.fields(cls) if field.name != "key"}
        entries = dict(values)
        if key_fields is not None:
            for name in key_fields:
                if name in fields:
                    raise TypeError(f"'{name}' is both a key field and a field of {cls.__name__}")
            missing_key = [name for name in key_fields if name not in entries]
            if missing_key:
                raise KeyError(f"No entries for the key fields {missing_key}")
            key = make_key({name: entries.pop(name) for name in key_fields})

        extra = [name for name in entries if name not in fields]
        if extra and not ignore_extra:
            raise TypeError(f"{cls.__name__} has no fields {extra}; its fields are {list(fields)}")
        missing = [name for name, field in fields.items()
                   if name not in entries and field.default is attrs.NOTHING]
        if missing:
            raise TypeError(f"{cls.__name__}.from_dict: missing required fields {missing}")
        kwargs = {fields[name].alias: value for name, value in entries.items() if name in fields}
        if key is not None:
            kwargs["key"] = key
        return cls(**kwargs)


@dataclass_transform(kw_only_default=True, frozen_default=True, eq_default=False,
                     field_specifiers=(attrs.field, column, array_column, image_var, data_array_var,
                                       data_tree_var))
def task_result[T: TaskResult](cls: type[T]) -> type[T]:
    """
    Make a `TaskResult` subclass into a frozen attrs class with keyword-only fields, and find
    each field's marker.
    :param cls: type[TaskResult]
        The subclass to decorate.
    :return: type[TaskResult]
        The decorated class.
    """
    if not (isinstance(cls, type) and issubclass(cls, TaskResult)):
        raise TypeError(f"@task_result can only decorate subclasses of TaskResult, got {cls!r}")
    if cls.key_from is None and any(base.key_from is not None for base in cls.__mro__[1:]
                                    if issubclass(base, TaskResult)):
        raise TypeError(f"{cls.__name__} cannot turn off key_from, which a base class sets")
    transformer = _optional_key if cls.key_from is not None else None
    result_cls = attrs.define(cls, kw_only=True, frozen=True, eq=False, field_transformer=transformer)
    result_cls._markers = _find_markers(result_cls)
    return result_cls


def _optional_key(cls: type, fields: list[attrs.Attribute]) -> list[attrs.Attribute]:
    """
    attrs field transformer for a class with `key_from`: the key is built from fields in
    `__attrs_post_init__`, so it is no longer a required constructor argument, and its validator is
    dropped (the built key is a NamedTuple by construction).
    """
    return [field.evolve(default=None, validator=None) if field.name == "key" else field for field in fields]


def _find_markers(cls: type[TaskResult]) -> dict[str, Marker]:
    """
    Find the marker of every field of a decorated TaskResult class, and check that no two column
    markers write the same column, and that a target marker's target is neither a table nor written
    by another field. A `Column` gets its quantity type and uncertainty from the field's annotation.
    :return: dict[str, Marker]
        Each field's marker, by field name; the key is not included.
    """
    hints = get_type_hints(cls, include_extras=True)
    key_fields = _check_key_from(cls, hints)
    markers = {}
    for field in attrs.fields(cls):
        if field.name != "key" and field.name not in key_fields:
            marker = _field_marker(cls, field, hints[field.name])
            if isinstance(marker, Column):
                marker = _column_for_annotation(f"{cls.__name__}.{field.name}", marker, hints[field.name])
            markers[field.name] = marker

    columns = {}
    for name, marker in markers.items():
        if isinstance(marker, ColumnMarker):
            for column_name in marker.columns(name):
                place = (marker.table(), column_name)
                if place in columns:
                    raise TypeError(f"{cls.__name__}: fields '{columns[place]}' and '{name}' both write "
                                    f"column '{place[1]}' of table '{place[0]}'")
                columns[place] = name

    tables = {table for table, _ in columns}
    owners = {}
    for name, marker in markers.items():
        if isinstance(marker, TargetMarker):
            target = marker.target_name(name)
            if target in tables:
                raise TypeError(f"{cls.__name__}: target '{target}' of field '{name}' is also a table")
            if target in owners:
                raise TypeError(f"{cls.__name__}: fields '{owners[target]}' and '{name}' both write "
                                f"target '{target}'")
            owners[target] = name
    return markers


def _check_key_from(cls: type[TaskResult], hints: dict[str, Any]) -> tuple[str, ...]:
    """
    Check a class's `key_from`: at least one field, none repeated, each a field of the class
    annotated as a plain scalar and with no marker.
    :return: tuple[str, ...]
        The key fields; empty if the class does not set `key_from`.
    """
    if cls.key_from is None:
        return ()
    key_fields = tuple(cls.key_from)
    if not key_fields:
        raise TypeError(f"{cls.__name__}.key_from needs at least one field")
    if len(set(key_fields)) != len(key_fields):
        raise TypeError(f"{cls.__name__}.key_from repeats a field: {key_fields}")
    fields = {field.name: field for field in attrs.fields(cls) if field.name != "key"}
    for name in key_fields:
        if name not in fields:
            raise TypeError(f"{cls.__name__} has no field '{name}' to build its key from")
        if MARKER_KEY in fields[name].metadata or any(
                isinstance(item, Marker) for item in getattr(hints[name], "__metadata__", ())):
            raise TypeError(f"'{name}' is a key field, so it cannot have a marker")
        members = _hint_members(hints[name])
        if not all(isinstance(t, type) and issubclass(t, KEY_VALUE_TYPES) for t in members):
            raise TypeError(f"'{name}' is a key field, so it must be annotated as a str, int, float, "
                            f"complex, bool or numpy scalar type, got {hints[name]!r}")
    return key_fields


def _field_marker(cls: type[TaskResult], field: attrs.Attribute, hint: Any) -> Marker:
    """
    Find one field's marker. In order: a field function's marker, an Annotated marker, a marker
    from the class's `type_rules`, `Column` for scalar types; otherwise the field is an error.
    """
    where = f"{cls.__name__}.{field.name}"
    from_function = field.metadata.get(MARKER_KEY)
    from_annotation = [item for item in getattr(hint, "__metadata__", ()) if isinstance(item, Marker)]
    if len(from_annotation) > 1:
        raise TypeError(f"{where} has more than one marker in its annotation")
    if from_function and from_annotation:
        raise TypeError(f"{where} has a marker from a field function and another in its annotation; "
                        f"use only one")
    if from_function:
        return from_function
    if from_annotation:
        return from_annotation[0]

    value_types = _value_types(hint)
    for rule_type, marker in cls.type_rules.items():
        if all(issubclass(t, rule_type) for t in value_types):
            return marker
    if all(issubclass(t, SCALAR_TYPES) for t in value_types):
        return Column()
    raise TypeError(f"{where} has type {hint!r}, which needs a marker: only scalar fields default to "
                    f"Column. Use a field function such as array_column(), an Annotated marker, or "
                    f"an entry in {cls.__name__}.type_rules.")


def _column_for_annotation(where: str, marker: Column, hint: Any) -> Column:
    """
    Set a Column's quantity type and uncertainty from its field's annotation. A union must not mix
    quantities with other values, nor values with and without an uncertainty; a quantity needs a
    unit.
    """
    members = _hint_members(hint)
    quantities = {quantity_type_for_hint(t) for t in members}
    if len(quantities) > 1:
        raise TypeError(f"{where} mixes quantities with other values in its annotation {hint!r}")
    quantity = quantities.pop() if quantities else None
    magnitudes = [quantity.magnitude_hint(t) if quantity else t for t in members]
    uncertain = {isinstance(t, type) and issubclass(t, UFloat) for t in magnitudes}
    if len(uncertain) > 1:
        raise TypeError(f"{where} mixes values with and without an uncertainty in its annotation {hint!r}")
    if quantity is not None and marker.unit is None:
        raise TypeError(f"{where} holds quantities, so it needs a unit, e.g. column(unit=\"DN\")")
    return attrs.evolve(marker, quantity=quantity, uncertain=bool(uncertain and uncertain.pop()))


def _hint_members(hint: Any) -> tuple:
    """
    The annotations a field's values may have: the annotation without Annotated, a union split into
    its members, None left out.
    """
    if get_origin(hint) is Annotated:
        hint = get_args(hint)[0]
    members = get_args(hint) if get_origin(hint) in (Union, types.UnionType) else (hint,)
    return tuple(t for t in members if t is not type(None))


def _value_types(hint: Any) -> tuple:
    """
    The types a field's values may have, from `_hint_members`. A quantity annotation such as
    ``pint.Quantity[UFloat]`` is returned as its quantity class; anything else that is not a class
    (e.g. list[float]) is returned as `object`, so that it matches no scalar type or type rule.
    """
    def value_type(t: Any) -> type:
        quantity = quantity_type_for_hint(t)
        return t if isinstance(t, type) else quantity.cls if quantity else object
    return tuple(value_type(t) for t in _hint_members(hint))


@attrs.define
class TaskResultCollector:
    """
    Gathers the TaskResults of one class as a task or batch produces them, in the order they
    arrive, then freezes them into an `AggregateTaskResult`.

    :param result_class: type[TaskResult]
        The `@task_result` class of the results to collect. Every result must be of exactly this
        class, and every key of the same NamedTuple type.
    """
    result_class: type[TaskResult]
    _results: list[TaskResult] = attrs.field(factory=list, init=False)
    _frozen: bool = attrs.field(default=False, init=False)

    def __attrs_post_init__(self) -> None:
        if not (isinstance(self.result_class, type) and issubclass(self.result_class, TaskResult)
                and attrs.has(self.result_class)):
            raise TypeError(f"A TaskResultCollector needs a @task_result class, got {self.result_class!r}")

    def add(self, result: TaskResult) -> None:
        """
        Add one result.
        :param result: TaskResult
            The result, of class `result_class`.
        """
        self._check_not_frozen()
        if type(result) is not self.result_class:
            raise TypeError(f"This collector holds {self.result_class.__name__} results, "
                            f"got {type(result).__name__}")
        if self._results and type(result.key) is not type(self._results[0].key):
            raise TypeError(f"Every key must have the same key fields: got {result.key._fields}, "
                            f"expected {self._results[0].key._fields}")
        self._results.append(result)

    def __iadd__(self, result: TaskResult) -> "TaskResultCollector":
        self.add(result)
        return self

    def __len__(self) -> int:
        return len(self._results)

    def freeze(self) -> "AggregateTaskResult":
        """
        Build the aggregate of the results collected. The collector is emptied and cannot be used
        again, since the aggregate shares the results' arrays.
        :return: AggregateTaskResult
        """
        self._check_not_frozen()
        results, self._results, self._frozen = self._results, [], True
        return AggregateTaskResult._from_results(self.result_class, results)

    def _check_not_frozen(self) -> None:
        if self._frozen:
            raise RuntimeError("This TaskResultCollector was frozen and cannot be used again")


@attrs.frozen(eq=False, repr=False)
class AggregateTaskResult:
    """
    The combined results of a task, built by `TaskResultCollector.freeze`.

    Each target is looked up by name, e.g. ``agg["ptc"]``, and holds one entry per result, in the
    order of `key_index`. Column markers write DataFrames indexed by `key_index`; a DataFrame's
    ``attrs["units"]`` maps each column that has a unit to it. Target markers write targets of
    their own, such as an image bundle for an `ImageVar`, or None when the target is absent.

    :param result_class: type[TaskResult]
        The class of the results.
    :param key_type: type[tuple] | None
        The NamedTuple type of the results' keys; None if there were no results.
    :param key_index: pd.MultiIndex
        The results' keys, one level per key field, in the order the results were collected.
    :param data: dict[str, Any]
        The targets, by name.
    """
    result_class: type[TaskResult]
    key_type: type[tuple] | None
    key_index: pd.MultiIndex
    _data: dict[str, Any] = attrs.field(alias="data")

    @classmethod
    def _from_results(cls, result_class: type[TaskResult],
                      results: list[TaskResult]) -> "AggregateTaskResult":
        key_type = type(results[0].key) if results else None
        if key_type is None:
            # A MultiIndex needs a level, even when there is no key to name it after
            key_index = pd.MultiIndex(levels=[[]], codes=[[]])
        else:
            key_index = pd.MultiIndex.from_tuples([r.key for r in results], names=key_type._fields)

        data: dict[str, Any] = {}
        columns: dict[str, dict[str, Any]] = {}
        units: dict[str, dict[str, str]] = {}
        for name, marker in result_class._markers.items():
            values = [getattr(r, name) for r in results]
            if isinstance(marker, ColumnMarker):
                table = marker.table()
                data.setdefault(table, None)
                columns.setdefault(table, {}).update(marker.collect(name, values))
                units.setdefault(table, {}).update(
                    {c: marker.unit for c in marker.columns(name) if marker.unit})
            elif isinstance(marker, TargetMarker):
                data[marker.target_name(name)] = marker.collect(name, [r.key for r in results], values)
            else:
                raise TypeError(f"{result_class.__name__}.{name}: {type(marker).__name__} fields "
                                f"cannot be collected yet")

        for table, table_columns in columns.items():
            clashes = sorted(set(table_columns) & set(key_type._fields if key_type else ()))
            if clashes:
                raise ValueError(f"Columns {clashes} of table '{table}' have the same names as key fields")
            frame = pd.DataFrame(table_columns, index=key_index)
            frame.attrs["units"] = units[table]
            data[table] = frame
        return cls(result_class=result_class, key_type=key_type, key_index=key_index, data=data)

    @classmethod
    def concat(cls, aggregates: Iterable["AggregateTaskResult"]) -> "AggregateTaskResult":
        """
        Concatenate aggregates of the same result class, e.g. the batches of a lazy task, like
        `pd.concat`: each target's entries in the order of the aggregates. Empty aggregates are
        skipped.
        :param aggregates: Iterable[AggregateTaskResult]
            At least one aggregate; all must have the same result class and key type.
        :return: AggregateTaskResult
            A new aggregate; the ones given are unchanged.
        """
        aggregates = list(aggregates)
        if not aggregates:
            raise ValueError("concat needs at least one AggregateTaskResult")
        result_class = aggregates[0].result_class
        for agg in aggregates:
            if agg.result_class is not result_class:
                raise TypeError(f"Cannot concatenate {result_class.__name__} and "
                                f"{agg.result_class.__name__} results")
        full = [agg for agg in aggregates if agg.key_type is not None]
        if not full:
            return aggregates[0]
        key_type = full[0].key_type
        for agg in full:
            if agg.key_type is not key_type:
                raise TypeError(f"Every key must have the same key fields: got {agg.key_type._fields}, "
                                f"expected {key_type._fields}")

        owners = _target_owners(result_class)
        data = {}
        for name, target in full[0]._data.items():
            if name in owners:
                field_name, marker = owners[name]
                data[name] = marker.concat(field_name, [agg._data[name] for agg in full])
            else:
                data[name] = pd.concat([agg._data[name] for agg in full])
                data[name].attrs = copy.deepcopy(target.attrs)
        key_index = full[0].key_index.append([agg.key_index for agg in full[1:]])
        return cls(result_class=result_class, key_type=key_type, key_index=key_index, data=data)

    @property
    def targets(self) -> dict[str, str]:
        """:return: dict[str, str], each target's name and kind, e.g. {"ptc": "dataframe"}."""
        owners = _target_owners(self.result_class)
        return {name: owners[name][1].kind if name in owners else "dataframe" for name in self._data}

    def target_names(self, name: str) -> pd.Series:
        """
        The variable name or node path of each result in an xarray target, so that a key's entry
        is found without parsing names, e.g. ``agg["diff"][agg.target_names("diff").loc[("A", 1)]]``.
        :param name: str
            Name of a target written by a `DataArrayVar` or `DataTreeVar`.
        :return: pd.Series
            The names, indexed by `key_index`.
        """
        self[name]  # an unknown target is a KeyError, as for []
        owners = _target_owners(self.result_class)
        marker = owners[name][1] if name in owners else None
        if not isinstance(marker, (DataArrayVar, DataTreeVar)):
            raise TypeError(f"target '{name}' is a {self.targets[name]}; only xarray targets have names "
                            f"for their entries")
        return pd.Series([marker.key_name(key) for key in self.key_index], index=self.key_index, dtype=object)

    def __getitem__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise KeyError(f"No target '{name}'; the targets are {list(self._data)}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._data

    def __len__(self) -> int:
        """:return: int, the number of results."""
        return len(self.key_index)

    def __repr__(self) -> str:
        return (f"AggregateTaskResult({self.result_class.__name__}, {len(self)} results, "
                f"targets={list(self._data)})")


def _target_owners(result_class: type[TaskResult]) -> dict[str, tuple[str, TargetMarker]]:
    """:return: dict, the field name and marker of each target marker's target, by target name."""
    return {marker.target_name(name): (name, marker) for name, marker in result_class._markers.items()
            if isinstance(marker, TargetMarker)}

"""
The redesigned TaskResult: one result of a task, identified by a key.

A `TaskResult` holds a single result, such as one row of a PTC table or one bias-subtracted
image, rather than the whole output of a task run. Each task defines a subclass with typed fields
and decorates it with `@task_result`; results are frozen once created. Each field has a marker
(see result_markers) that decides how it is checked and combined. See the design notes in
docs/design/task_result_redesign.md.
"""
import types
from typing import Annotated, Any, ClassVar, Union, dataclass_transform, get_args, get_origin, get_type_hints

import attrs
from uncertainties import UFloat

from .result_keys import is_named_tuple
from .result_markers import MARKER_KEY, SCALAR_TYPES, Column, ColumnMarker, Marker, array_column, column
from .result_units import quantity_type_for_hint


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

    :param key: tuple
        The NamedTuple identifying this result, e.g. made with
        `eregion.experimental.result_keys.make_key`.
    """
    key: tuple = attrs.field(validator=_check_key)

    # Markers for fields of types with no marker of their own, e.g. {MyThing: MyThingMarker()}
    type_rules: ClassVar[dict[type, Marker]] = {}
    # Each field's marker, by field name; filled in by @task_result
    _markers: ClassVar[dict[str, Marker]] = {}

    def __attrs_post_init__(self) -> None:
        for name, marker in self._markers.items():
            marker.validate(name, getattr(self, name))

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return (type(self.key) is type(other.key) and self.key == other.key
                and all(marker.equal(getattr(self, name), getattr(other, name))
                        for name, marker in self._markers.items()))

    __hash__ = None


@dataclass_transform(kw_only_default=True, frozen_default=True, eq_default=False,
                     field_specifiers=(attrs.field, column, array_column))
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
    result_cls = attrs.define(cls, kw_only=True, frozen=True, eq=False)
    result_cls._markers = _find_markers(result_cls)
    return result_cls


def _find_markers(cls: type[TaskResult]) -> dict[str, Marker]:
    """
    Find the marker of every field of a decorated TaskResult class, and check that no two column
    markers write the same column. A `Column` gets its quantity type and uncertainty from the
    field's annotation.
    :return: dict[str, Marker]
        Each field's marker, by field name; the key is not included.
    """
    hints = get_type_hints(cls, include_extras=True)
    markers = {}
    for field in attrs.fields(cls):
        if field.name != "key":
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
    return markers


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

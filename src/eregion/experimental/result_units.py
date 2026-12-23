"""
Quantity types that TaskResult fields may hold: values with a unit, from a units library.

Markers handle quantities only through the `QuantityType` interface, and a marker's unit is a plain
string that each value's own library converts to. Only pint is supported so far; another library,
such as astropy.units, is supported by adding an entry to `QUANTITY_TYPES`. See the design notes in
docs/design/task_result_redesign.md.
"""
from typing import Any, get_args, get_origin

import pint


class QuantityType:
    """
    How markers handle the quantities of one units library.

    :param cls: type
        The library's quantity class, which field values are checked against.
    """
    cls: type

    def matches(self, hint: Any) -> bool:
        """
        Whether a field annotation, without Annotated and None, is one of this library's quantities.
        :param hint: Any
            The annotation, e.g. ``pint.Quantity[UFloat]``.
        :return: bool
        """
        raise NotImplementedError

    def magnitude_hint(self, hint: Any) -> Any:
        """
        The annotation of the magnitudes of a quantity annotation, e.g. ``UFloat`` for
        ``pint.Quantity[UFloat]``; ``float`` when the annotation does not say.
        :param hint: Any
            An annotation for which `matches` is true.
        :return: Any
        """
        raise NotImplementedError

    def magnitude(self, value: Any) -> Any:
        """:return: Any, the magnitude of a quantity, in its own unit."""
        raise NotImplementedError

    def is_compatible(self, value: Any, unit: str) -> bool:
        """:return: bool, whether a quantity can be converted to `unit`."""
        raise NotImplementedError

    def magnitude_in(self, value: Any, unit: str) -> Any:
        """:return: Any, the magnitude of a quantity converted to `unit`."""
        raise NotImplementedError


class PintQuantityType(QuantityType):
    """pint quantities, annotated as ``pint.Quantity`` or e.g. ``pint.Quantity[UFloat]``."""
    cls = pint.Quantity

    def matches(self, hint: Any) -> bool:
        origin = get_origin(hint) or hint
        return isinstance(origin, type) and issubclass(origin, pint.Quantity)

    def magnitude_hint(self, hint: Any) -> Any:
        args = get_args(hint)
        return args[0] if args else float

    def magnitude(self, value: pint.Quantity) -> Any:
        return value.magnitude

    def is_compatible(self, value: pint.Quantity, unit: str) -> bool:
        return value.is_compatible_with(unit)

    def magnitude_in(self, value: pint.Quantity, unit: str) -> Any:
        return value.m_as(unit)


# The supported quantity types, tried in order
QUANTITY_TYPES: tuple[QuantityType, ...] = (PintQuantityType(),)


def quantity_type_for_hint(hint: Any) -> QuantityType | None:
    """
    :param hint: Any
        A field annotation, without Annotated and None.
    :return: QuantityType | None
        The quantity type the annotation names, or None if it is not a quantity.
    """
    return next((qt for qt in QUANTITY_TYPES if qt.matches(hint)), None)


def quantity_type_for_value(value: Any) -> QuantityType | None:
    """
    :param value: Any
        A field value.
    :return: QuantityType | None
        The quantity type of the value, or None if it is not a quantity.
    """
    return next((qt for qt in QUANTITY_TYPES if isinstance(value, qt.cls)), None)

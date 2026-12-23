"""
Markers that decide how the fields of TaskResults are combined into an aggregate.

A marker is attached to a field in either of two ways, which give the same result:

    mean: float = column(target="ptc")                       # a field function, like dataclasses.field
    mean: Annotated[float, Column(target="ptc")]             # an Annotated annotation

A field of a scalar type with no marker is a `Column`. See the design notes in
docs/design/task_result_redesign.md.
"""
from abc import ABC, abstractmethod
from typing import Any

import attrs
import numpy as np
import pint
from uncertainties import UFloat

# Key under which a field function stores its marker in the attrs field's metadata
MARKER_KEY = "eregion_marker"

# Name of the DataFrame that column markers write to when they name no target
DEFAULT_TABLE = "table"

# Types whose fields are a Column when they carry no marker.
# Known problem: naming pint.Quantity here ties the markers to pint, which the design must not
# do. To be fixed in a later step, which handles quantities through a library-independent interface.
SCALAR_TYPES = (int, float, complex, str, bool, np.generic, pint.Quantity, UFloat)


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


@attrs.frozen(kw_only=True)
class Column(ColumnMarker):
    """A scalar, stored as a DataFrame column with one row per TaskResult."""

    def validate(self, name: str, value: Any) -> None:
        if value is not None and not (isinstance(value, SCALAR_TYPES) and np.ndim(value) == 0):
            raise TypeError(f"'{name}' is a Column, so it must hold a scalar, "
                            f"got {type(value).__name__}: {value!r}")


@attrs.frozen(kw_only=True)
class ArrayColumn(ColumnMarker):
    """An array, stored in a DataFrame column holding one array per TaskResult."""

    def validate(self, name: str, value: Any) -> None:
        if value is not None and not isinstance(value, np.ndarray):
            raise TypeError(f"'{name}' is an ArrayColumn, so it must hold a numpy array, "
                            f"got {type(value).__name__}")

    def equal(self, a: Any, b: Any) -> bool:
        return np.array_equal(a, b)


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

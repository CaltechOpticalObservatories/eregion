"""
The redesigned TaskResult: one result of a task, identified by a key.

A `TaskResult` holds a single result, such as one row of a PTC table or one bias-subtracted
image, rather than the whole output of a task run. Each task defines a subclass with typed fields
and decorates it with `@task_result`; results are frozen once created. See the design notes in
docs/design/task_result_redesign.md.
"""
from typing import Any, dataclass_transform

import attrs


def _check_key(instance: Any, attribute: attrs.Attribute, value: Any) -> None:
    # A key is a NamedTuple (see result_keys), i.e. a tuple that carries its field names
    if not (isinstance(value, tuple) and hasattr(value, "_fields")):
        raise TypeError(f"'{attribute.name}' must be a NamedTuple key (see "
                        f"eregion.experimental.result_keys), got {type(value).__name__}: {value!r}")


@attrs.define(kw_only=True, frozen=True)
class TaskResult:
    """
    Base class for one result of a task.

    Subclasses declare their fields as class annotations and are decorated with `@task_result`,
    which makes them attrs classes: every field is a keyword argument of the constructor, and the
    result cannot be changed once created.

    :param key: tuple
        The NamedTuple identifying this result, e.g. made with
        `eregion.experimental.result_keys.make_key`.
    """
    key: tuple = attrs.field(validator=_check_key)


@dataclass_transform(kw_only_default=True, frozen_default=True, field_specifiers=(attrs.field,))
def task_result[T: TaskResult](cls: type[T]) -> type[T]:
    """
    Make a `TaskResult` subclass into a frozen attrs class with keyword-only fields.
    :param cls: type[TaskResult]
        The subclass to decorate.
    :return: type[TaskResult]
        The decorated class.
    """
    if not (isinstance(cls, type) and issubclass(cls, TaskResult)):
        raise TypeError(f"@task_result can only decorate subclasses of TaskResult, got {cls!r}")
    return attrs.define(cls, kw_only=True, frozen=True)

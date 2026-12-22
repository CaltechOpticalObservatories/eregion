"""
Keys that identify TaskResults.

A key is a NamedTuple of the values that identify one result, e.g. (det_id, output, exptime). Its
fields are not declared in advance: they come from whatever identifies the data, mostly the image
creation task, so the NamedTuple types are made here when first needed. The same field names, in
the same order, always give the same type.
"""
from collections import namedtuple
from collections.abc import Mapping
from functools import cache
from typing import Any


def is_named_tuple(value: Any) -> bool:
    """
    Whether a value is a NamedTuple instance, such as a key: a tuple that carries its field names.
    :param value: Any
        The value to check.
    :return: bool
    """
    return isinstance(value, tuple) and hasattr(value, "_fields")


@cache
def key_type(fields: tuple[str, ...]) -> type[tuple]:
    """
    Return the NamedTuple type for keys with these fields, creating it on first use.
    :param fields: tuple[str, ...]
        Field names, in order. Each must be a valid Python identifier not starting with '_'.
    :return: type[tuple]
        The key type, the same object every time for the same field names.
    """
    if not fields:
        raise ValueError("A key needs at least one field")
    cls = namedtuple("Key", fields)
    cls.__reduce__ = _reduce_key
    return cls


def _reduce_key(key: tuple):
    # The type is made at runtime, so pickle cannot find it by name: rebuild it from its fields instead
    return _rebuild_key, (key._fields, tuple(key))


def _rebuild_key(fields: tuple[str, ...], values: tuple) -> tuple:
    return key_type(fields)(*values)


def make_key(values: Mapping[str, Any]) -> tuple:
    """
    Make a key from a mapping of field name -> value, e.g. an image's `image_type` dict.
    :param values: Mapping[str, Any]
        The key's fields and their values, in the order the fields should have.
    :return: tuple
        A key of type `key_type(tuple(values))`.
    """
    return key_type(tuple(values))(**values)


def extend_key(key: tuple, **extra: Any) -> tuple:
    """
    Return a key with extra fields added after the existing ones, e.g. to tell apart the results
    for each output of one image: ``extend_key(img_key, output="A1")``.
    :param key: tuple
        The key to extend; it is not modified.
    :param extra: Any
        The fields to add and their values.
    :return: tuple
        A new key of the type for the combined field names.
    """
    clashes = [name for name in extra if name in key._fields]
    if clashes:
        raise ValueError(f"Key {key} already has the fields {clashes}")
    return make_key({**key._asdict(), **extra})

import collections
import copy
import importlib
import pickle
from typing import NamedTuple

import pytest

import eregion.experimental
from eregion.experimental.result_keys import extend_key, is_named_tuple, key_type, make_key


def test_importing_experimental_package_warns():
    with pytest.warns(UserWarning, match="experimental") as record:
        module = importlib.reload(eregion.experimental)
    # Reloading defines ExperimentalWarning afresh, so compare against the reloaded class
    assert any(warning.category is module.ExperimentalWarning for warning in record)


class Point(NamedTuple):
    x: float
    y: float


LegacyPoint = collections.namedtuple("LegacyPoint", ["x", "y"])


@pytest.mark.parametrize("value", [make_key({"det_id": "A"}), Point(1.0, 2.0), LegacyPoint(1.0, 2.0)])
def test_is_named_tuple_accepts_named_tuples(value):
    assert is_named_tuple(value)


@pytest.mark.parametrize("value", [("A", 1), {"det_id": "A"}, "A", None, Point])
def test_is_named_tuple_rejects_other_values(value):
    assert not is_named_tuple(value)


def test_key_type_is_the_same_for_the_same_fields():
    assert key_type(("det_id", "output")) is key_type(("det_id", "output"))


def test_key_type_depends_on_field_order():
    assert key_type(("det_id", "output")) is not key_type(("output", "det_id"))


def test_key_type_rejects_no_fields():
    with pytest.raises(ValueError, match="at least one field"):
        key_type(())


def test_key_type_rejects_invalid_field_names():
    with pytest.raises(ValueError):
        key_type(("det id",))


def test_make_key_keeps_values_and_field_order():
    key = make_key({"det_id": "A", "output": 1, "exptime": 30.0})

    assert key._fields == ("det_id", "output", "exptime")
    assert key == ("A", 1, 30.0)
    assert key.exptime == 30.0
    assert type(key) is key_type(("det_id", "output", "exptime"))


def test_extend_key_adds_fields_after_existing_ones():
    key = make_key({"det_id": "A"})
    extended = extend_key(key, output="A1", region="image")

    assert extended._fields == ("det_id", "output", "region")
    assert extended == ("A", "A1", "image")
    assert key == ("A",)


def test_extend_key_rejects_existing_fields():
    key = make_key({"det_id": "A", "output": 1})
    with pytest.raises(ValueError, match="output"):
        extend_key(key, output=2)


def test_key_survives_pickling():
    key = make_key({"det_id": "A", "output": 1})
    loaded = pickle.loads(pickle.dumps(key))

    assert loaded == key
    assert type(loaded) is type(key)


def test_key_survives_deepcopy():
    key = make_key({"det_id": "A", "output": 1})
    copied = copy.deepcopy(key)

    assert copied == key
    assert type(copied) is type(key)

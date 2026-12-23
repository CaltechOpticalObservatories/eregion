import pickle
from typing import Annotated

import attrs
import numpy as np
import pint
import pytest
import xarray as xr
from uncertainties import UFloat, ufloat

from eregion.experimental.result_keys import make_key
from eregion.experimental.result_markers import Column, array_column, column, data_array_var
from eregion.experimental.results import TaskResult, TaskResultCollector, task_result


@task_result
class NoiseRow(TaskResult):
    noise: float
    region: str = "image"


@task_result
class NoisePSDRow(NoiseRow):
    peak_freq: float = 0.0


KEY = make_key({"det_id": "A", "output": 1})


def test_fields_are_set_from_keyword_arguments():
    row = NoiseRow(key=KEY, noise=3.2, region="overscan")

    assert row.key == KEY
    assert row.noise == 3.2
    assert row.region == "overscan"


def test_defaults_are_used_for_missing_fields():
    assert NoiseRow(key=KEY, noise=3.2).region == "image"


def test_missing_required_field_raises():
    with pytest.raises(TypeError, match="noise"):
        NoiseRow(key=KEY)


def test_missing_key_raises():
    with pytest.raises(TypeError, match="key"):
        NoiseRow(noise=3.2)


def test_fields_are_keyword_only():
    with pytest.raises(TypeError):
        NoiseRow(KEY, 3.2)


@pytest.mark.parametrize("bad_key", [("A", 1), {"det_id": "A"}, "A"])
def test_key_must_be_a_namedtuple(bad_key):
    with pytest.raises(TypeError, match="NamedTuple key"):
        NoiseRow(key=bad_key, noise=3.2)


def test_results_are_frozen():
    row = NoiseRow(key=KEY, noise=3.2)
    with pytest.raises(attrs.exceptions.FrozenInstanceError):
        row.noise = 4.0


def test_subclass_inherits_parent_fields():
    row = NoisePSDRow(key=KEY, noise=3.2, peak_freq=0.5)

    assert [field.name for field in attrs.fields(NoisePSDRow)] == ["key", "noise", "region", "peak_freq"]
    assert (row.noise, row.region, row.peak_freq) == (3.2, "image", 0.5)


def test_decorator_rejects_classes_that_are_not_task_results():
    with pytest.raises(TypeError, match="subclasses of TaskResult"):
        @task_result
        class NotAResult:
            noise: float


def test_result_survives_pickling():
    row = NoiseRow(key=KEY, noise=3.2)
    loaded = pickle.loads(pickle.dumps(row))

    assert loaded == row
    assert type(loaded.key) is type(KEY)


@task_result
class PTCRow(TaskResult):
    mean: float = column(column_name="signal")
    resid: np.ndarray = array_column()
    exptime: float = 0.0


def test_from_dict_with_key():
    row = NoiseRow.from_dict({"noise": 3.2, "region": "overscan"}, key=KEY)

    assert row == NoiseRow(key=KEY, noise=3.2, region="overscan")


def test_from_dict_builds_the_key_from_key_fields_in_their_order():
    row = NoiseRow.from_dict({"noise": 3.2, "output": 1, "det_id": "A"}, key_fields=("det_id", "output"))

    assert row.key == KEY
    assert type(row.key) is type(KEY)
    assert row.noise == 3.2


def test_from_dict_missing_key_entry_is_an_error():
    with pytest.raises(KeyError, match="output"):
        NoiseRow.from_dict({"noise": 3.2, "det_id": "A"}, key_fields=("det_id", "output"))


@pytest.mark.parametrize("key_args", [{}, {"key": KEY, "key_fields": ("det_id",)}])
def test_from_dict_needs_exactly_one_of_key_and_key_fields(key_args):
    with pytest.raises(TypeError, match="exactly one of key= and key_fields="):
        NoiseRow.from_dict({"noise": 3.2}, **key_args)


def test_from_dict_key_field_that_is_also_a_field_is_an_error():
    with pytest.raises(TypeError, match="'region' is both a key field and a field"):
        NoiseRow.from_dict({"noise": 3.2, "region": "image"}, key_fields=("region",))


def test_from_dict_unknown_entries_are_listed_with_the_fields():
    with pytest.raises(TypeError, match=r"\['gain', 'peak'\].*\['noise', 'region'\]"):
        NoiseRow.from_dict({"noise": 3.2, "gain": 1.5, "peak": 0.1}, key=KEY)


def test_from_dict_can_ignore_unknown_entries():
    row = NoiseRow.from_dict({"noise": 3.2, "gain": 1.5}, key=KEY, ignore_extra=True)

    assert row == NoiseRow(key=KEY, noise=3.2)


def test_from_dict_key_entry_is_not_a_field():
    with pytest.raises(TypeError, match=r"\['key'\]"):
        NoiseRow.from_dict({"noise": 3.2, "key": KEY}, key=KEY)


def test_from_dict_matches_field_names_not_column_names():
    values = {"mean": 100.0, "resid": np.zeros(3)}

    assert PTCRow.from_dict(values, key=KEY).mean == 100.0
    with pytest.raises(TypeError, match=r"\['signal'\]"):
        PTCRow.from_dict({"signal": 100.0, "resid": np.zeros(3)}, key=KEY)


def test_from_dict_uses_defaults_for_missing_entries():
    assert NoiseRow.from_dict({"noise": 3.2}, key=KEY).region == "image"


def test_from_dict_names_every_missing_required_field():
    with pytest.raises(TypeError, match=r"missing required fields \['mean', 'resid'\]"):
        PTCRow.from_dict({"exptime": 30.0}, key=KEY)


def test_from_dict_values_are_checked_by_their_markers():
    with pytest.raises(TypeError, match="'resid' is an ArrayColumn"):
        PTCRow.from_dict({"mean": 100.0, "resid": [0.0, 0.0]}, key=KEY)
    with pytest.raises(TypeError, match="'mean' cannot hold a value with an uncertainty"):
        PTCRow.from_dict({"mean": ufloat(100.0, 1.0), "resid": np.zeros(3)}, key=KEY)


def test_from_dict_works_on_subclasses():
    row = NoisePSDRow.from_dict({"noise": 3.2, "peak_freq": 0.5}, key=KEY)

    assert row == NoisePSDRow(key=KEY, noise=3.2, peak_freq=0.5)


def test_from_dict_does_not_change_the_dict():
    values = {"noise": 3.2, "det_id": "A", "output": 1}

    NoiseRow.from_dict(values, key_fields=("det_id", "output"))

    assert values == {"noise": 3.2, "det_id": "A", "output": 1}


@task_result
class KeyedRow(TaskResult):
    key_from = ("det_id", "output")
    det_id: str
    output: int
    mean: float = column(target="ptc")


def keyed_row(**overrides):
    return KeyedRow(**({"det_id": "A", "output": 1, "mean": 100.0} | overrides))


def test_key_from_builds_the_key_from_fields_in_order():
    row = keyed_row()

    assert row.key == KEY
    assert type(row.key) is type(KEY)


def test_key_from_rejects_a_key_argument():
    with pytest.raises(TypeError, match=r"KeyedRow builds its key from \('det_id', 'output'\)"):
        keyed_row(key=KEY)


def test_key_from_leaves_the_class_annotations_alone():
    # Python 3.14 computes annotations lazily, so the decorator must not edit them
    assert "key" not in KeyedRow.__annotations__
    assert attrs.fields(KeyedRow).key.default is None


def test_key_from_fields_have_no_markers():
    assert list(KeyedRow._markers) == ["mean"]


def test_key_from_accepts_plain_and_numpy_scalars():
    @task_result
    class Row(TaskResult):
        key_from = ("s", "i", "f", "c", "b", "g", "n")
        s: str
        i: int
        f: float
        c: complex
        b: bool
        g: np.float32
        n: str | None

    row = Row(s="A", i=np.int64(2), f=3.0, c=1 + 2j, b=True, g=np.float32(0.5), n=None)

    assert tuple(row.key) == ("A", 2, 3.0, 1 + 2j, True, np.float32(0.5), None)


def test_key_from_rejects_a_value_that_is_not_a_scalar():
    with pytest.raises(TypeError, match="'det_id' is a key field, so it must hold"):
        keyed_row(det_id=["A"])


@pytest.mark.parametrize("key_from, message", [
    (("det_id", "nope"), "has no field 'nope'"),
    (("key",), "has no field 'key'"),
    (("det_id", "det_id"), "repeats"),
    ((), "at least one field"),
])
def test_bad_key_from_is_an_error_when_the_class_is_defined(key_from, message):
    namespace = {"key_from": key_from, "__annotations__": {"det_id": str, "mean": float}}
    with pytest.raises(TypeError, match=message):
        task_result(type("Row", (TaskResult,), namespace))


@pytest.mark.parametrize("annotation", [np.ndarray, list[str], UFloat, pint.Quantity])
def test_key_field_must_be_annotated_as_a_plain_scalar(annotation):
    with pytest.raises(TypeError, match="'det_id' is a key field, so it must be annotated"):
        @task_result
        class Row(TaskResult):
            key_from = ("det_id",)
            det_id: annotation


def test_key_field_cannot_have_a_marker():
    with pytest.raises(TypeError, match="'det_id' is a key field, so it cannot have a marker"):
        @task_result
        class Row(TaskResult):
            key_from = ("det_id",)
            det_id: str = column()
    with pytest.raises(TypeError, match="'det_id' is a key field, so it cannot have a marker"):
        @task_result
        class AnnotatedRow(TaskResult):
            key_from = ("det_id",)
            det_id: Annotated[str, Column()]


def test_key_from_is_inherited():
    @task_result
    class Row(KeyedRow):
        gain: float = 1.0

    assert Row(det_id="B", output=2, mean=1.0).key == make_key({"det_id": "B", "output": 2})


def test_key_from_cannot_be_turned_off_in_a_subclass():
    with pytest.raises(TypeError, match="cannot turn off key_from"):
        @task_result
        class Row(KeyedRow):
            key_from = None


def test_keyed_result_survives_pickling_and_compares_by_key():
    row = keyed_row()

    assert pickle.loads(pickle.dumps(row)) == row
    assert keyed_row() == row
    assert keyed_row(det_id="B") != row


def test_from_dict_builds_the_key_from_key_from_fields():
    row = KeyedRow.from_dict({"det_id": "A", "output": 1, "mean": 100.0})

    assert row == keyed_row()


@pytest.mark.parametrize("key_args", [{"key": KEY}, {"key_fields": ("det_id",)}])
def test_from_dict_takes_no_key_arguments_with_key_from(key_args):
    with pytest.raises(TypeError, match="takes neither key= nor key_fields="):
        KeyedRow.from_dict({"det_id": "A", "output": 1, "mean": 100.0}, **key_args)


def test_key_from_fields_are_only_in_the_key_index():
    collector = TaskResultCollector(KeyedRow)
    collector.add(keyed_row())

    table = collector.freeze()["ptc"]

    assert list(table.columns) == ["mean"]
    assert list(table.index.names) == ["det_id", "output"]


def test_xarray_targets_still_reject_none_key_values():
    @task_result
    class Row(TaskResult):
        key_from = ("det_id",)
        det_id: str | None
        diff: xr.DataArray = data_array_var()

    collector = TaskResultCollector(Row)
    collector.add(Row(det_id=None, diff=xr.DataArray(np.zeros(2), dims=("x",))))

    with pytest.raises(ValueError, match="'diff': key field 'det_id' .*None"):
        collector.freeze()

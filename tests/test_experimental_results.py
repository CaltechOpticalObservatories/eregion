import pickle

import attrs
import numpy as np
import pytest
from uncertainties import ufloat

from eregion.experimental.result_keys import make_key
from eregion.experimental.result_markers import array_column, column
from eregion.experimental.results import TaskResult, task_result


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

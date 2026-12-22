import pickle

import attrs
import pytest

from eregion.experimental.result_keys import make_key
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

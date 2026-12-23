from typing import Annotated

import attrs
import numpy as np
import pytest

from eregion.experimental.result_keys import make_key
from eregion.experimental.result_markers import ArrayColumn, Column, Marker, array_column, column
from eregion.experimental.results import TaskResult, task_result

KEY = make_key({"det_id": "A", "output": 1})


@task_result
class PTCRow(TaskResult):
    mean: float = column(target="ptc", column_name="signal", unit="DN")
    var: Annotated[float, Column(target="ptc")]
    resid: np.ndarray = array_column(target="ptc")
    exptime: float | None = None


def make_row(**overrides):
    values = dict(key=KEY, mean=100.0, var=90.0, resid=np.zeros(3))
    return PTCRow(**(values | overrides))


def test_field_function_marker_is_found():
    marker = PTCRow._markers["mean"]

    assert marker == Column(target="ptc", column_name="signal", unit="DN")
    assert (marker.table(), marker.column("mean")) == ("ptc", "signal")


def test_annotated_marker_is_found():
    assert PTCRow._markers["var"] == Column(target="ptc")


def test_unmarked_scalar_defaults_to_column_in_default_table():
    marker = PTCRow._markers["exptime"]

    assert marker == Column()
    assert (marker.table(), marker.column("exptime")) == ("table", "exptime")


def test_field_function_default_is_used():
    @task_result
    class Row(TaskResult):
        noise: float = column(default=0.0)

    assert Row(key=KEY).noise == 0.0


def test_annotated_field_default_is_used():
    @task_result
    class Row(TaskResult):
        noise: Annotated[float, Column(unit="DN")] = 0.0

    assert Row(key=KEY).noise == 0.0


def test_markers_are_inherited():
    @task_result
    class PTCRowWithGain(PTCRow):
        gain: float = 1.0

    assert PTCRowWithGain._markers["mean"] == PTCRow._markers["mean"]
    assert PTCRowWithGain._markers["gain"] == Column()


def test_both_marker_styles_on_one_field_is_an_error():
    with pytest.raises(TypeError, match="field function and another in its annotation"):
        @task_result
        class Row(TaskResult):
            noise: Annotated[float, Column()] = column()


def test_two_annotated_markers_on_one_field_is_an_error():
    with pytest.raises(TypeError, match="more than one marker"):
        @task_result
        class Row(TaskResult):
            noise: Annotated[float, Column(), Column()]


@pytest.mark.parametrize("annotation", [np.ndarray, list[float], dict, object])
def test_unmarked_non_scalar_field_is_an_error(annotation):
    with pytest.raises(TypeError, match="needs a marker"):
        @task_result
        class Row(TaskResult):
            value: annotation


def test_two_fields_writing_one_column_is_an_error():
    with pytest.raises(TypeError, match="both write column 'signal' of table 'ptc'"):
        @task_result
        class Row(TaskResult):
            mean: float = column(target="ptc", column_name="signal")
            median: float = column(target="ptc", column_name="signal")


def test_same_column_name_in_different_tables_is_allowed():
    @task_result
    class Row(TaskResult):
        mean: float = column(target="ptc")
        mean_check: float = column(target="diagnostics", column_name="mean")

    assert Row._markers["mean_check"].table() == "diagnostics"


class Thing:
    pass


@attrs.frozen(kw_only=True)
class ThingMarker(Marker):
    def validate(self, name, value):
        if not isinstance(value, Thing):
            raise TypeError(f"'{name}' must be a Thing")


def test_type_rules_give_a_marker_to_unmarked_fields():
    @task_result
    class Row(TaskResult):
        type_rules = {Thing: ThingMarker()}
        thing: Thing

    assert Row._markers["thing"] == ThingMarker()
    with pytest.raises(TypeError, match="must be a Thing"):
        Row(key=KEY, thing="not a thing")


def test_column_rejects_non_scalar_values():
    with pytest.raises(TypeError, match="'mean' is a Column"):
        make_row(mean=np.ones(3))


def test_column_accepts_none():
    assert make_row(exptime=None).exptime is None


def test_array_column_rejects_lists():
    with pytest.raises(TypeError, match="'resid' is an ArrayColumn"):
        make_row(resid=[0.0, 0.0, 0.0])


def test_results_with_equal_arrays_are_equal():
    assert make_row() == make_row()
    assert make_row() != make_row(resid=np.ones(3))
    assert make_row() != make_row(mean=101.0)


def test_results_with_different_key_types_are_not_equal():
    other_key = make_key({"det_id": "A", "amp": 1})

    assert make_row() != make_row(key=other_key)


def test_results_are_not_hashable():
    with pytest.raises(TypeError):
        hash(make_row())


def test_marker_without_validate_cannot_be_created():
    @attrs.frozen(kw_only=True)
    class NoValidate(Marker):
        pass

    with pytest.raises(TypeError, match="abstract method 'validate'"):
        NoValidate()

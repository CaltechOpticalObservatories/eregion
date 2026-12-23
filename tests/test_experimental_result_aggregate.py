import numpy as np
import pandas as pd
import pint
import pytest
from uncertainties import UFloat, ufloat

from eregion.experimental.result_keys import make_key
from eregion.experimental.result_markers import array_column, column
from eregion.experimental.results import AggregateTaskResult, TaskResult, TaskResultCollector, task_result

ureg = pint.get_application_registry()


@task_result
class PTCRow(TaskResult):
    mean: float = column(target="ptc", column_name="signal")
    resid: np.ndarray = array_column(target="ptc")
    gain: UFloat = column(target="ptc", unit="DN/electron")
    exptime: pint.Quantity = column(unit="s")


@task_result
class OtherRow(TaskResult):
    noise: float


def key(det_id="A", output=1):
    return make_key({"det_id": det_id, "output": output})


def make_row(k=None, mean=100.0, resid=None, exptime=None):
    return PTCRow(key=k or key(), mean=mean, resid=np.zeros(3) if resid is None else resid,
                  gain=ufloat(1.5, 0.1), exptime=exptime or ureg.Quantity(30.0, "s"))


def freeze(*rows):
    collector = TaskResultCollector(PTCRow)
    for row in rows:
        collector.add(row)
    return collector.freeze()


def test_columns_go_to_their_tables_in_field_order():
    agg = freeze(make_row())

    assert agg.targets == {"ptc": "dataframe", "table": "dataframe"}
    assert list(agg["ptc"].columns) == ["signal", "resid", "gain", "gain_err"]
    assert list(agg["table"].columns) == ["exptime"]


def test_rows_keep_their_order_and_repeated_keys():
    agg = freeze(make_row(key("B", 2), mean=1.0), make_row(key("A", 1), mean=2.0),
                 make_row(key("B", 2), mean=3.0))

    assert len(agg) == 3
    assert list(agg["ptc"]["signal"]) == [1.0, 2.0, 3.0]
    assert list(agg["ptc"].index) == [("B", 2), ("A", 1), ("B", 2)]


def test_index_is_a_multiindex_named_after_the_key_fields():
    agg = freeze(make_row())

    assert isinstance(agg["ptc"].index, pd.MultiIndex)
    assert list(agg["ptc"].index.names) == ["det_id", "output"]
    assert agg.key_type is type(key())


def test_one_field_key_still_gives_a_multiindex():
    agg = freeze(make_row(make_key({"det_id": "A"})))

    assert isinstance(agg["ptc"].index, pd.MultiIndex)
    assert list(agg["ptc"].index.names) == ["det_id"]


def test_tables_can_be_queried_by_key_field():
    agg = freeze(make_row(key("A"), mean=1.0), make_row(key("B"), mean=2.0))

    assert list(agg["ptc"].query('det_id == "B"')["signal"]) == [2.0]


def test_array_cells_are_the_original_arrays():
    arrays = [np.zeros(3), np.ones(5)]

    agg = freeze(make_row(resid=arrays[0]), make_row(resid=arrays[1]))

    assert agg["ptc"]["resid"].iloc[0] is arrays[0]
    assert agg["ptc"]["resid"].iloc[1] is arrays[1]


def test_quantities_are_converted_to_the_column_unit():
    agg = freeze(make_row(exptime=ureg.Quantity(2.0, "min")), make_row(exptime=ureg.Quantity(500.0, "ms")))

    assert agg["table"]["exptime"].dtype == np.float64
    assert list(agg["table"]["exptime"]) == [120.0, 0.5]


def test_uncertainties_are_split_into_two_float_columns():
    agg = freeze(make_row())

    assert agg["ptc"]["gain"].iloc[0] == 1.5
    assert agg["ptc"]["gain_err"].iloc[0] == 0.1


def test_units_are_recorded_for_each_table():
    agg = freeze(make_row())

    assert agg["ptc"].attrs["units"] == {"gain": "DN/electron", "gain_err": "DN/electron"}
    assert agg["table"].attrs["units"] == {"exptime": "s"}


def test_none_becomes_nan():
    @task_result
    class Row(TaskResult):
        noise: float | None = None

    collector = TaskResultCollector(Row)
    collector += Row(key=key(), noise=1.0)
    collector += Row(key=key())

    noise = collector.freeze()["table"]["noise"]

    assert noise.dtype == np.float64
    assert np.isnan(noise.iloc[1])


def test_freezing_an_empty_collector_gives_empty_tables():
    agg = TaskResultCollector(PTCRow).freeze()

    assert len(agg) == 0
    assert agg.key_type is None
    assert list(agg["ptc"].columns) == ["signal", "resid", "gain", "gain_err"]
    assert len(agg["ptc"]) == 0


def test_collector_counts_its_results():
    collector = TaskResultCollector(PTCRow)
    collector += make_row()
    collector += make_row()

    assert len(collector) == 2


def test_results_of_another_class_are_rejected():
    collector = TaskResultCollector(PTCRow)

    with pytest.raises(TypeError, match="OtherRow"):
        collector.add(OtherRow(key=key(), noise=1.0))


def test_results_with_another_key_type_are_rejected():
    collector = TaskResultCollector(PTCRow)
    collector.add(make_row())

    with pytest.raises(TypeError, match="key fields"):
        collector.add(make_row(make_key({"det_id": "A", "amp": 1})))


def test_collector_needs_a_decorated_result_class():
    with pytest.raises(TypeError, match="TaskResult"):
        TaskResultCollector(dict)


def test_freezing_consumes_the_collector():
    collector = TaskResultCollector(PTCRow)
    collector.add(make_row())
    collector.freeze()

    assert len(collector) == 0
    with pytest.raises(RuntimeError, match="frozen"):
        collector.add(make_row())
    with pytest.raises(RuntimeError, match="frozen"):
        collector.freeze()


def test_column_named_like_a_key_field_is_an_error():
    @task_result
    class Row(TaskResult):
        det_id: str

    collector = TaskResultCollector(Row)
    collector.add(Row(key=key(), det_id="A"))

    with pytest.raises(ValueError, match="det_id"):
        collector.freeze()


def test_unknown_target_is_a_key_error_listing_the_targets():
    agg = freeze(make_row())

    assert "ptc" in agg
    assert "nope" not in agg
    with pytest.raises(KeyError, match="ptc"):
        agg["nope"]


def test_concat_stacks_tables_in_order():
    first = freeze(make_row(key("A"), mean=1.0))
    second = freeze(make_row(key("B"), mean=2.0), make_row(key("A"), mean=3.0))

    agg = AggregateTaskResult.concat([first, second])

    assert len(agg) == 3
    assert list(agg["ptc"]["signal"]) == [1.0, 2.0, 3.0]
    assert list(agg["ptc"].index.names) == ["det_id", "output"]
    assert agg["ptc"].attrs["units"] == first["ptc"].attrs["units"]
    assert len(first) == 1


def test_concat_skips_empty_aggregates():
    full = freeze(make_row())
    empty = TaskResultCollector(PTCRow).freeze()

    agg = AggregateTaskResult.concat([empty, full, empty])

    assert len(agg) == 1
    assert agg.key_type is type(key())
    assert list(agg["ptc"].index.names) == ["det_id", "output"]


def test_concat_of_only_empty_aggregates_is_empty():
    empty = TaskResultCollector(PTCRow).freeze()

    assert len(AggregateTaskResult.concat([empty, empty])) == 0


def test_concat_rejects_another_result_class():
    other = TaskResultCollector(OtherRow)
    other.add(OtherRow(key=key(), noise=1.0))

    with pytest.raises(TypeError, match="OtherRow"):
        AggregateTaskResult.concat([freeze(make_row()), other.freeze()])


def test_concat_rejects_another_key_type():
    with pytest.raises(TypeError, match="key fields"):
        AggregateTaskResult.concat([freeze(make_row()), freeze(make_row(make_key({"det_id": "A"})))])


def test_concat_needs_at_least_one_aggregate():
    with pytest.raises(ValueError, match="at least one"):
        AggregateTaskResult.concat([])

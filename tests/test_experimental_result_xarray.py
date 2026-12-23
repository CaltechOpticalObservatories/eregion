import numpy as np
import pytest
import xarray as xr

from eregion.experimental.result_keys import make_key
from eregion.experimental.result_markers import DataArrayVar, DataTreeVar, data_array_var, data_tree_var
from eregion.experimental.results import AggregateTaskResult, TaskResult, TaskResultCollector, task_result


@task_result
class BiasRow(TaskResult):
    mean: float = 0.0
    master: xr.DataArray = data_array_var(dims=("y", "x"), unit="DN", description="master bias")
    spectrum: xr.Dataset | xr.DataArray | None = data_tree_var(default=None)


@task_result
class DiagRow(TaskResult):
    diag: xr.DataArray | None = data_array_var(default=None)


@task_result
class SpectrumRow(TaskResult):
    spectrum: xr.Dataset = data_tree_var()


def key(det_id="A", output=1):
    return make_key({"det_id": det_id, "output": output})


def array(value=0.0, shape=(2, 3), x=None):
    return xr.DataArray(np.full(shape, value), dims=("y", "x"), coords=None if x is None else {"x": x})


def spectrum(n=5):
    return xr.Dataset({"counts": ("wavelength", np.arange(n, dtype=float))},
                      coords={"wavelength": np.linspace(400.0, 700.0, n)})


def freeze(*rows, result_class=BiasRow):
    collector = TaskResultCollector(result_class)
    for row in rows:
        collector.add(row)
    return collector.freeze()


def row(k=None, master=None, spec=None):
    return BiasRow(key=k or key(), master=array() if master is None else master, spectrum=spec)


# DataArrayVar

def test_markers_are_found_and_targets_listed():
    assert BiasRow._markers["master"] == DataArrayVar(dims=("y", "x"), unit="DN", description="master bias")
    assert BiasRow._markers["spectrum"] == DataTreeVar()
    assert freeze(row()).targets == {"table": "dataframe", "master": "dataset", "spectrum": "datatree"}


def test_data_array_var_needs_a_data_array():
    with pytest.raises(TypeError, match="'master' is a DataArrayVar, so it must hold an xarray DataArray"):
        row(master=np.zeros((2, 3)))


def test_data_array_var_checks_dims():
    with pytest.raises(ValueError, match=r"'master' must have dims \('y', 'x'\), got \('x', 'y'\)"):
        row(master=xr.DataArray(np.zeros((3, 2)), dims=("x", "y")))


def test_each_result_is_a_variable_named_by_its_key_with_the_key_in_attrs():
    first, second = array(1.0), array(2.0)

    ds = freeze(row(key("A", 1), first), row(key("B", 2), second))["master"]

    assert list(ds.data_vars) == ["A|1", "B|2"]
    assert ds["B|2"].attrs == {"key.det_id": "B", "key.output": 2, "key_fields": ["det_id", "output"],
                               "units": "DN", "description": "master bias"}
    assert ds.attrs == {}
    assert np.shares_memory(ds["A|1"].values, first.values)
    assert first.attrs == {}


def test_float_key_values_are_rendered_with_str():
    k = make_key({"det_id": "A", "exptime": 30.0})

    assert list(freeze(row(k))["master"].data_vars) == ["A|30.0"]


def test_arrays_of_different_sizes_are_an_error():
    with pytest.raises(ValueError, match="'master': the arrays do not share one grid"):
        freeze(row(key("A"), array(shape=(2, 3))), row(key("B"), array(shape=(2, 4))))


def test_coordinate_on_only_some_results_is_an_error():
    with pytest.raises(ValueError, match="'master' has a coordinate on dimension 'x' in some results"):
        freeze(row(key("A"), array(x=[0, 1, 2])), row(key("B"), array()))


def test_different_coordinates_are_an_error():
    with pytest.raises(ValueError, match="'master': the arrays do not share one grid"):
        freeze(row(key("A"), array(x=[0, 1, 2])), row(key("B"), array(x=[100, 101, 102])))


def test_equal_coordinates_are_kept():
    ds = freeze(row(key("A"), array(x=[5, 6, 7])), row(key("B"), array(x=[5, 6, 7])))["master"]

    assert list(ds["x"].values) == [5, 6, 7]


def test_repeated_key_is_an_error():
    with pytest.raises(ValueError, match="'master': keys .* give the same name 'A|1'"):
        freeze(row(key("A", 1)), row(key("A", 1)))


def test_keys_rendering_to_the_same_name_are_an_error():
    with pytest.raises(ValueError, match="give the same name 'A|1|2'"):
        freeze(row(make_key({"a": "A", "b": "1|2"})), row(make_key({"a": "A|1", "b": "2"})))


@pytest.mark.parametrize("value, problem", [("A/B", "contains '/'"), (None, "None"), (True, "bool")])
def test_unusable_key_values_are_an_error(value, problem):
    with pytest.raises(ValueError, match=f"'master': key field 'det_id' .*{problem}"):
        freeze(row(key(value)))


def test_array_absent_from_every_result_is_none():
    agg = freeze(DiagRow(key=key("A")), DiagRow(key=key("B")), result_class=DiagRow)

    assert agg["diag"] is None
    assert agg.targets == {"diag": "dataset"}


def test_array_present_in_only_some_results_is_an_error():
    with pytest.raises(ValueError, match="'diag' holds an array in 1 of 2 results"):
        freeze(DiagRow(key=key("A"), diag=array()), DiagRow(key=key("B")), result_class=DiagRow)


def test_empty_collector_gives_empty_xarray_targets():
    agg = TaskResultCollector(BiasRow).freeze()

    assert isinstance(agg["master"], xr.Dataset) and len(agg["master"].data_vars) == 0
    assert isinstance(agg["spectrum"], xr.DataTree) and agg["spectrum"].is_leaf


def test_concat_merges_datasets_in_order():
    agg = AggregateTaskResult.concat([freeze(row(key("A"))), freeze(row(key("B")), row(key("C")))])

    assert list(agg["master"].data_vars) == ["A|1", "B|1", "C|1"]


def test_concat_rejects_a_name_in_two_aggregates():
    with pytest.raises(ValueError, match="'master': the names \\['A|1'\\] are in more than one aggregate"):
        AggregateTaskResult.concat([freeze(row(key("A"))), freeze(row(key("A")))])


def test_concat_rejects_mixed_coordinates_across_aggregates():
    with pytest.raises(ValueError, match="coordinate on dimension 'x'"):
        AggregateTaskResult.concat([freeze(row(key("A"), array(x=[0, 1, 2]))), freeze(row(key("B")))])


def test_concat_of_present_and_absent_arrays_is_an_error():
    with pytest.raises(ValueError, match="'diag' holds arrays in some aggregates and not in others"):
        AggregateTaskResult.concat([freeze(DiagRow(key=key("A"), diag=array()), result_class=DiagRow),
                                    freeze(DiagRow(key=key("B")), result_class=DiagRow)])


# DataTreeVar

def test_data_tree_var_needs_a_data_array_or_dataset():
    with pytest.raises(TypeError, match="'spectrum' is a DataTreeVar, so it must hold an xarray DataArray or "
                                        "Dataset"):
        row(spec=np.zeros(3))


def test_each_result_is_a_node_at_its_key_path_with_the_key_in_attrs():
    first = spectrum(5)

    tree = freeze(row(key("A", 1), spec=first), row(key("B", 2), spec=spectrum(8)))["spectrum"]

    assert sorted(leaf.path for leaf in tree.leaves) == ["/A/1", "/B/2"]
    assert tree["B/2"].attrs == {"key.det_id": "B", "key.output": 2, "key_fields": ["det_id", "output"]}
    assert len(tree["B/2"]["counts"]) == 8
    assert np.shares_memory(tree["A/1"]["counts"].values, first["counts"].values)
    assert first.attrs == {}


def test_data_array_is_stored_as_a_variable_named_after_the_field():
    tree = freeze(row(spec=xr.DataArray(np.arange(4.0), dims=("wavelength",))))["spectrum"]

    assert list(tree["A/1"].data_vars) == ["spectrum"]


def test_empty_key_value_is_an_error_for_a_tree():
    with pytest.raises(ValueError, match="'spectrum': key field 'det_id' .*empty"):
        freeze(row(key(""), spec=spectrum()))


def test_repeated_key_is_an_error_for_a_tree():
    with pytest.raises(ValueError, match="'spectrum': keys .* give the same name '/A/1'"):
        freeze(SpectrumRow(key=key("A", 1), spectrum=spectrum()),
               SpectrumRow(key=key("A", 1), spectrum=spectrum()), result_class=SpectrumRow)


def test_concat_joins_trees():
    agg = AggregateTaskResult.concat([freeze(row(key("A"), spec=spectrum())),
                                      freeze(row(key("B"), spec=spectrum(3)))])

    assert sorted(leaf.path for leaf in agg["spectrum"].leaves) == ["/A/1", "/B/1"]
    assert len(agg["spectrum"]["B/1"]["counts"]) == 3


def test_concat_rejects_a_path_in_two_trees():
    def batch():
        return freeze(SpectrumRow(key=key("A"), spectrum=spectrum()), result_class=SpectrumRow)

    with pytest.raises(ValueError, match=r"'spectrum': the names \['/A/1'\] are in more than one aggregate"):
        AggregateTaskResult.concat([batch(), batch()])


# target_names

def test_target_names_map_keys_to_variable_names():
    agg = freeze(row(key("A", 1), array(1.0)), row(key("B", 2), array(2.0)))

    names = agg.target_names("master")

    assert names.index.equals(agg.key_index)
    assert list(names) == ["A|1", "B|2"]
    assert float(agg["master"][names.loc[("B", 2)]][0, 0]) == 2.0


def test_target_names_map_keys_to_node_paths():
    agg = freeze(row(key("B", 2), spec=spectrum()), row(key("A", 1), spec=spectrum()))

    assert list(agg.target_names("spectrum")) == ["/B/2", "/A/1"]


def test_target_names_are_only_for_xarray_targets():
    with pytest.raises(TypeError, match="target 'table' is a dataframe"):
        freeze(row()).target_names("table")

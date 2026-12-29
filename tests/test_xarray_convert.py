import json

import numpy as np
import pint
import pytest
import xarray as xr
from astropy import units

from eregion.io.fits_artifact import FITSArtifact
from eregion.io.xarray_convert import add_dataset, read_dataset


def _save_and_load(artifact, path):
    artifact.save(path)
    return FITSArtifact.load(path)


def _dataset():
    attrs = {
        "key.det_id": "A",
        "key.output": 1,
        "key.exptime": 30.0,
        "key_fields": ["det_id", "output", "exptime"],
        "units": "e-",
        "note": "it's ünïcode",
        "missing": float("nan"),
        "NAXIS": 9,
    }
    return xr.Dataset(
        {
            "A|1|30.0": (("y", "x"), np.arange(12, dtype="f4").reshape(3, 4), attrs),
            "a|1|30.0": (("y", "x"), np.zeros((3, 4), "i2")),
            "counts": (("y",), np.arange(3, dtype="u8")),
            "mask": (("y", "x"), np.eye(3, 4, dtype=bool)),
            "mean": ((), np.float32(2.5)),
        },
        coords={
            "x": ("x", np.arange(4) * 0.5, {"units": "pix"}),
            "y": ["top", "middle", "ünïcode"],
            "exptime": 30.0,
        },
        attrs={"run": 7},
    )


def test_dataset_round_trips(tmp_path):
    dataset = _dataset()
    artifact = FITSArtifact.make_empty()
    add_dataset(artifact, dataset, "diff")

    loaded = read_dataset(_save_and_load(artifact, tmp_path / "a.fits"), "diff")
    xr.testing.assert_identical(loaded, dataset)
    for name in dataset.variables:
        assert loaded[name].dtype == dataset[name].dtype


@pytest.mark.parametrize("shape", [(6,), (2, 3), (0,)])
def test_text_is_stored_in_a_table(tmp_path, shape):
    text = np.resize(["a", "ünïcode", "", "bb", "c", "d"], shape)
    dataset = xr.Dataset({"v": (("x", "y")[: len(shape)], text)})
    artifact = FITSArtifact.make_empty()
    add_dataset(artifact, dataset, "d")
    loaded = _save_and_load(artifact, tmp_path / "a.fits")
    xr.testing.assert_identical(read_dataset(loaded, "d"), dataset)
    assert [name for name, _ in loaded.tables()] == ["D/1"]


def test_numpy_attributes_come_back_as_python_values():
    dataset = xr.Dataset(attrs={"n": np.int64(3), "a": np.arange(2), "t": (1, 2)})
    artifact = FITSArtifact.make_empty()
    add_dataset(artifact, dataset, "d")
    assert read_dataset(artifact, "d").attrs == {"n": 3, "a": [0, 1], "t": [1, 2]}


@pytest.mark.parametrize(
    "values", [np.ones(2, "c16"), np.array(["2026-01-01"] * 2, "M8[ns]")]
)
def test_unsupported_variable_is_an_error_and_adds_nothing(values):
    artifact = FITSArtifact.make_empty()
    dataset = xr.Dataset({"good": ("x", np.ones(2)), "bad": ("x", values)})
    with pytest.raises(TypeError, match="cannot store 'bad'"):
        add_dataset(artifact, dataset, "d")
    assert list(artifact) == []


@pytest.mark.parametrize("unit", [units.m, pint.UnitRegistry().m])
def test_variables_with_units_are_not_implemented(unit):
    dataset = xr.Dataset({"v": ("x", np.ones(3) * unit)})
    artifact = FITSArtifact.make_empty()
    with pytest.raises(NotImplementedError, match="'v': storing values with units"):
        add_dataset(artifact, dataset, "d")
    assert list(artifact) == []


@pytest.mark.parametrize(
    "dataset",
    [
        xr.Dataset({1: ("x", np.ones(2))}),
        xr.Dataset({"v": ("x", np.ones(2), {1: 2})}),
        xr.Dataset(attrs={1: 2}),
    ],
)
def test_names_which_are_not_text_are_an_error(dataset):
    with pytest.raises(TypeError, match="cannot store the name 1"):
        add_dataset(FITSArtifact.make_empty(), dataset, "d")


def test_unknown_layout_version_is_an_error():
    artifact = FITSArtifact.make_empty()
    text = json.dumps({"version": 99})
    artifact.add_dense_array(np.frombuffer(text.encode(), np.uint8), "d")
    with pytest.raises(ValueError, match="'d' has version 99"):
        read_dataset(artifact, "d")


def test_unsupported_attribute_is_an_error():
    with pytest.raises(TypeError, match="attribute of type object"):
        add_dataset(FITSArtifact.make_empty(), xr.Dataset(attrs={"a": object()}), "d")

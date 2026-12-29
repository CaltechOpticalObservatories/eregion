import json

import numpy as np
import pint
import pytest
import xarray as xr
from astropy import units
from astropy.io import fits
from astropy.table import Table

from eregion.io.fits_artifact import FITSArtifact
from eregion.io.xarray_convert import (
    add_dataset,
    add_datatree,
    read_dataset,
    read_datatree,
)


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


def _datatree():
    nodes = {
        f"/A/{i}": xr.Dataset(
            {"w": ("b", np.arange(i + 2.0))}, {"b": np.arange(i + 2)}, {"key": i}
        )
        for i in range(3)
    }
    # the other nodes inherit x, but not t
    root = xr.Dataset(coords={"t": 3.5, "x": [10.0, 20.0]}, attrs={"run": 7})
    return xr.DataTree.from_dict({"/": root, **nodes}, name="spectra")


@pytest.mark.parametrize("path", ["/", "/A"])
def test_datatree_round_trips(tmp_path, path):
    # the second case is part of a larger tree
    tree = _datatree()[path]
    artifact = FITSArtifact.make_empty()
    add_datatree(artifact, tree, "tree")
    loaded = read_datatree(_save_and_load(artifact, tmp_path / "a.fits"), "tree")
    xr.testing.assert_identical(loaded, tree.copy())
    assert loaded.name == tree.name
    assert "x" in loaded.coords


def test_everything_in_one_file(tmp_path):
    artifact = FITSArtifact.make_empty()
    artifact.toplevel_metadata["RUN"] = 7
    artifact.add_data(np.ones((2, 3)), "arr")
    artifact.add_data(Table({"i": [1, 2]}), "tbl")
    add_dataset(artifact, _dataset(), "diff")
    add_datatree(artifact, _datatree(), "tree")

    loaded = _save_and_load(artifact, tmp_path / "a.fits")
    assert loaded.toplevel_metadata["RUN"] == 7
    np.testing.assert_array_equal(loaded["arr"].as_array(), np.ones((2, 3)))
    np.testing.assert_array_equal(loaded["tbl"].as_table()["i"], [1, 2])
    xr.testing.assert_identical(read_dataset(loaded, "diff"), _dataset())
    xr.testing.assert_identical(read_datatree(loaded, "tree"), _datatree())
    with pytest.raises(TypeError, match="'tree' is not a dataset"):
        read_dataset(loaded, "tree")


def test_file_is_readable_without_this_package(tmp_path):
    path = tmp_path / "a.fits"
    artifact = FITSArtifact.make_empty()
    add_dataset(artifact, _dataset(), "diff")
    artifact.save(path)

    with fits.open(path) as hdul:
        hdul.verify("exception")
        description = json.loads(hdul["diff"].data.tobytes())["dataset"]
        header = hdul[description["variables"]["A|1|30.0"]["item"]].header
        assert header["VARNAME"] == "A|1|30.0"
        assert header["DIMS"] == "y,x"
        assert header["BUNIT"] == "e-"
        assert header["key.det_id"] == "A"
        assert str(header.cards["key.output"]).startswith("HIERARCH key.output = 1 ")
        # attributes that a FITS header cannot hold are only in the JSON
        assert header["NAXIS"] == 2
        assert "missing" not in header and "note" not in header
        assert " ".join(header["COMMENT"]).count("Do not edit this header by hand") == 1
        text_header = hdul[description["variables"]["y"]["item"]].header
        assert text_header["VARNAME"] == "y"
        assert "UTF-8 JSON" in " ".join(hdul["diff"].header["COMMENT"])


def test_headers_say_where_a_variable_is_in_a_datatree(tmp_path):
    path = tmp_path / "a.fits"
    artifact = FITSArtifact.make_empty()
    add_datatree(artifact, _datatree(), "tree")
    artifact.save(path)
    with fits.open(path) as hdul:
        places = [(h.header["NODE"], h.header["VARNAME"]) for h in hdul[2:]]
    nodes = [(f"/A/{i}", var) for i in range(3) for var in ("w", "b")]
    assert sorted(places) == sorted([("/", "x"), *nodes])


def test_loading_ignores_the_readable_metadata(tmp_path):
    path = tmp_path / "a.fits"
    artifact = FITSArtifact.make_empty()
    add_dataset(artifact, _dataset(), "diff")
    artifact.save(path)
    with fits.open(path, mode="update") as hdul:
        hdul["diff/1"].header["VARNAME"] = "edited"
        hdul["diff/1"].header["key.output"] = 99
    xr.testing.assert_identical(
        read_dataset(FITSArtifact.load(path), "diff"), _dataset()
    )

import gc

import numpy as np
import pint
import pytest
from astropy import units
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from astropy.time import Time

from eregion.io.binary_artifact import (
    get_available_artifact_plugins,
    identify_and_load_artifact,
)
from eregion.io.fits_artifact import FITSArtifact


def _save_and_load(artifact, path):
    artifact.save(path)
    return FITSArtifact.load(path)


def test_fits_is_a_registered_format():
    assert get_available_artifact_plugins()["FITS"] is FITSArtifact


def test_empty_artifact_saves_as_a_valid_fits_file(tmp_path):
    path = tmp_path / "a.fits"
    FITSArtifact.make_empty().save(path)
    assert FITSArtifact.load(path).location == path
    with fits.open(path) as hdul:
        hdul.verify("exception")
        assert len(hdul) == 1


def test_save_only_overwrites_when_told_to(tmp_path):
    path = tmp_path / "a.fits"
    FITSArtifact.make_empty().save(path)
    with pytest.raises(OSError, match="already exists"):
        FITSArtifact.make_empty().save(path)
    FITSArtifact.load(path).save(path, allow_overwrite=True)


@pytest.mark.parametrize("name", ["a.fits", "a.fits.gz"])
def test_failed_overwrite_leaves_the_original_file(tmp_path, monkeypatch, name):
    path = tmp_path / name
    fits.PrimaryHDU(np.arange(6)).writeto(path)
    original = path.read_bytes()

    def disk_full(hdul, location, **kwargs):
        with open(location, "wb") as file:
            file.write(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(fits.HDUList, "writeto", disk_full)
        with pytest.raises(OSError, match="disk full"):
            FITSArtifact.load(path).save(path, allow_overwrite=True)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]

    FITSArtifact.load(path).save(path, allow_overwrite=True)
    np.testing.assert_array_equal(fits.getdata(path), np.arange(6))
    assert path.read_bytes()[:2] == original[:2]  # still compressed, if it was before
    assert list(tmp_path.iterdir()) == [path]


def test_overwriting_through_a_link_replaces_the_file_it_points_to(tmp_path):
    path, link = tmp_path / "a.fits", tmp_path / "link.fits"
    fits.PrimaryHDU(np.arange(6)).writeto(path)
    link.symlink_to(path)
    FITSArtifact.make_empty().save(link, allow_overwrite=True)
    assert link.is_symlink()
    assert fits.getheader(path)["NAXIS"] == 0


def test_saving_back_needs_a_file_loaded_for_writing(tmp_path):
    path = tmp_path / "a.fits"
    artifact = FITSArtifact.make_empty()
    with pytest.raises(ValueError, match="allow overwriting"):
        artifact.save()
    with pytest.raises(ValueError, match="readonly=False"):
        artifact.save(allow_overwrite=True)
    artifact.save(path)
    with pytest.raises(ValueError, match="readonly=False"):
        FITSArtifact.load(path).save(allow_overwrite=True)


@pytest.mark.parametrize(
    "dtype", ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"]
)
@pytest.mark.parametrize("shape", [(6,), (2, 3), (1, 2, 3)])
def test_arrays_round_trip(tmp_path, dtype, shape):
    array = np.arange(6, dtype=dtype).reshape(shape)
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(array, "arr")

    loaded = _save_and_load(artifact, tmp_path / "a.fits")["arr"].as_array()
    np.testing.assert_array_equal(loaded, array)
    assert loaded.dtype.newbyteorder("=") == array.dtype


def test_array_data_is_loaded_on_demand(tmp_path):
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "arr")
    item = _save_and_load(artifact, tmp_path / "a.fits")["arr"]
    assert item.metadata["NAXIS1"] == 3
    assert not item.is_loaded
    item.as_array()
    assert item.is_loaded


def test_renaming_an_item_does_not_rename_its_hdu():
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "arr")
    item = artifact["arr"]
    item.name = "other"
    assert item.name == "other"
    assert item.payload.name == "ARR"


def test_item_keeps_its_artifact_alive_until_detached():
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "arr")
    item = artifact["arr"]
    assert item.parent is artifact

    del artifact
    gc.collect()
    assert isinstance(item.parent, FITSArtifact)

    item.detach()
    gc.collect()
    assert item.parent is None
    np.testing.assert_array_equal(item.as_array(), np.ones(3))


def test_detaching_twice_is_harmless():
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "arr")
    item = artifact["arr"]
    item.detach()
    item.detach()
    assert item.parent is artifact


def test_names_ignore_case_and_must_be_unique():
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "arr")
    artifact.add_dense_array(np.ones(3), "other")
    assert [name for name, _ in artifact] == ["ARR", "OTHER"]
    assert "Arr" in artifact
    with pytest.raises(ValueError, match="already an item called 'ARR'"):
        artifact.add_dense_array(np.ones(3), "ARR")
    with pytest.raises(KeyError):
        artifact["missing"]


def test_unnamed_hdus_are_known_by_their_position(tmp_path):
    path = tmp_path / "a.fits"
    hdus = [fits.ImageHDU(np.ones(2)), fits.ImageHDU(np.ones(3), name="arr")]
    fits.HDUList([fits.PrimaryHDU(), *hdus, fits.ImageHDU(np.ones(4))]).writeto(path)

    artifact = FITSArtifact.load(path)
    assert [name for name, _ in artifact] == [1, "ARR", 3]
    for name, item in artifact:
        np.testing.assert_array_equal(artifact[name].as_array(), item.as_array())
    with pytest.raises(KeyError):
        artifact["1"]


@pytest.mark.parametrize("dtype", ["bool", "c16", "f2"])
def test_array_type_fits_cannot_hold_is_an_error(dtype):
    with pytest.raises(TypeError, match="'arr': FITS cannot hold"):
        FITSArtifact.make_empty().add_dense_array(np.ones(3, dtype), "arr")


@pytest.mark.parametrize("unit", [units.m, pint.UnitRegistry().m])
def test_arrays_with_units_are_not_implemented(unit):
    array = np.ones(3) * unit
    artifact = FITSArtifact.make_empty()
    with pytest.raises(NotImplementedError, match="'arr': storing values with units"):
        artifact.add_data(array, "arr")
    with pytest.raises(NotImplementedError, match="'arr': storing values with units"):
        artifact.add_dense_array(array, "arr")
    assert "arr" not in artifact


@pytest.mark.parametrize("dtype", ["f4", "i2", "u2"])
@pytest.mark.parametrize("mask", [[[0, 1, 0], [1, 0, 0]], np.ma.nomask])
def test_masked_arrays_round_trip(tmp_path, dtype, mask):
    values = np.arange(6, dtype=dtype).reshape(2, 3)
    array = np.ma.MaskedArray(values, mask=mask)
    artifact = FITSArtifact.make_empty()
    artifact.add_data(array, "arr", {"GAIN": 1.5})

    item = _save_and_load(artifact, tmp_path / "a.fits")["arr"]
    loaded = item.as_masked_array()
    np.testing.assert_array_equal(loaded.mask, np.ma.getmaskarray(array))
    np.testing.assert_array_equal(loaded.data, values)
    assert loaded.dtype.newbyteorder("=") == array.dtype
    np.testing.assert_array_equal(item.as_array(), values)
    assert item.metadata["GAIN"] == 1.5


def test_reading_a_plain_array_as_masked_warns_and_masks_nothing():
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "plain")
    with pytest.warns(UserWarning, match="'PLAIN' was not stored with a mask"):
        loaded = artifact["plain"].as_masked_array()
    np.testing.assert_array_equal(loaded.data, np.ones(3))
    np.testing.assert_array_equal(loaded.mask, [False] * 3)


def test_reading_a_mask_which_cannot_be_reached_is_an_error():
    artifact = FITSArtifact.make_empty()
    artifact.add_masked_array(np.ma.MaskedArray([1, 2], mask=[0, 1]), "arr")
    item = artifact["arr"]
    item.detach()
    del artifact
    gc.collect()
    with pytest.raises(TypeError, match="no longer loaded"):
        item.as_masked_array()


def test_masked_arrays_are_never_stored_without_their_mask():
    array = np.ma.MaskedArray([1, 2], mask=[0, 1])
    artifact = FITSArtifact.make_empty()
    with pytest.raises(TypeError, match="needs add_masked_array"):
        artifact.add_dense_array(array, "arr")
    artifact.add_dense_array(np.ones(2), "arr/mask")
    with pytest.raises(ValueError, match="already an item called 'arr/mask'"):
        artifact.add_masked_array(array, "arr")
    assert "arr" not in artifact


def test_saving_over_another_file_leaves_the_source_alone(tmp_path):
    source, other = tmp_path / "a.fits", tmp_path / "b.fits"
    artifact = FITSArtifact.make_empty()
    artifact.save(source)
    artifact.save(other)
    loaded = FITSArtifact.load(source, readonly=False)
    loaded.add_dense_array(np.ones(2), "new")
    loaded.save(other, allow_overwrite=True)
    assert "new" in FITSArtifact.load(other)
    assert "new" not in FITSArtifact.load(source)


@pytest.mark.parametrize("readonly", [True, False])
def test_adding_to_a_loaded_file(tmp_path, readonly):
    path = tmp_path / "a.fits"
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.arange(3, dtype="u2"), "first")
    artifact.save(path)

    loaded = FITSArtifact.load(path, readonly=readonly)
    loaded.add_dense_array(np.ones(2), "second")
    loaded.save(path if readonly else None, allow_overwrite=True)

    again = FITSArtifact.load(path)
    np.testing.assert_array_equal(again["first"].as_array(), [0, 1, 2])
    np.testing.assert_array_equal(again["second"].as_array(), [1, 1])


MDAT = {
    "GAIN": 1.5,
    "NREADS": 3,
    "DET_ID": "A",
    "GOOD": True,
    "BLANKED": None,
    "a longer key": 2,
    "dotted.key": 3,
}


def test_metadata_round_trips(tmp_path):
    artifact = FITSArtifact.make_empty()
    artifact.toplevel_metadata["RUN"] = 7
    artifact.add_dense_array(np.ones(3, "u2"), "arr", MDAT)

    loaded = _save_and_load(artifact, tmp_path / "a.fits")
    assert loaded.toplevel_metadata["RUN"] == 7
    assert loaded["arr"].metadata["GAIN"] == 1.5
    assert loaded.get_metadata_for("arr")["GAIN"] == 1.5
    assert loaded.full_metadata_nested == {"RUN": 7, "ARR": MDAT}
    assert loaded.full_metadata_flat == {
        "RUN": 7,
        **{f"ARR/{key}": val for key, val in MDAT.items()},
    }
    assert isinstance(loaded["arr"].metadata["dotted.key"], int)
    assert not loaded["arr"].is_loaded


@pytest.mark.parametrize(
    "key", ["NAXIS1", "bitpix", "BZERO", "EXTNAME", "TTYPE1", "COMMENT"]
)
def test_reserved_metadata_keys_are_an_error(key):
    artifact = FITSArtifact.make_empty()
    with pytest.raises(ValueError, match="reserved by FITS"):
        artifact.add_dense_array(np.ones(3), "arr", {key: 1})
    assert "arr" not in artifact


def _table():
    table = Table(
        {
            "i": np.arange(3, dtype="i4"),
            "u": np.arange(3, dtype="u2"),
            "f": [1.0, np.nan, 3.0],
            "b": [True, False, True],
            "s": ["", "bb", "ccc"],
            "v": np.ones((3, 2), "f4"),
        },
        meta={"RUN": 7},
    )
    table["f"].unit = "adu"
    return table


def test_tables_round_trip(tmp_path):
    table = _table()
    artifact = FITSArtifact.make_empty()
    artifact.add_table(table, "tbl", {"GAIN": 1.5})
    assert table.meta == {"RUN": 7}

    item = _save_and_load(artifact, tmp_path / "a.fits")["tbl"]
    assert not item.is_loaded

    loaded = item.as_table()
    assert loaded.colnames == table.colnames
    for name in table.colnames:
        np.testing.assert_array_equal(loaded[name], table[name])
        assert loaded[name].dtype.newbyteorder("=") == table[name].dtype
    assert loaded["f"].unit == "adu"
    assert loaded.meta == {"RUN": 7, "GAIN": 1.5}


def test_text_in_tables_need_not_be_ascii(tmp_path):
    table = Table({"s": ["ünïcode", "b"]})
    artifact = FITSArtifact.make_empty()
    artifact.add_table(table, "tbl")
    loaded = _save_and_load(artifact, tmp_path / "a.fits")["tbl"].as_table()
    assert loaded["s"].tolist() == table["s"].tolist() == ["ünïcode", "b"]


def test_times_in_tables_round_trip(tmp_path):
    dates = np.array(["2026-01-01T12:00:00.123456789", "2026-06-01"], "M8[ns]")
    times = Time([60000.1, 60001.2], format="mjd", scale="tai")
    table = Table({"date": dates, "time": times, "s": ["a", "b"]})
    artifact = FITSArtifact.make_empty()
    artifact.add_table(table, "tbl")
    artifact.add_table(table[:0], "empty")
    assert table["date"].dtype == dates.dtype

    loaded = _save_and_load(artifact, tmp_path / "a.fits")
    tbl = loaded["tbl"].as_table()
    np.testing.assert_array_equal(tbl["date"].to_value("datetime64"), dates)
    assert tbl["time"].scale == "tai"
    assert (tbl["time"] == times).all()
    assert tbl["s"].tolist() == ["a", "b"]
    assert len(loaded["empty"].as_table()) == 0


@pytest.mark.parametrize(
    "column",
    [
        MaskedColumn(["a", "b"], mask=[0, 1]),
        MaskedColumn([True, True], mask=[0, 1]),
        np.array(["2026-01-01", "NaT"], "M8[ns]"),
    ],
)
def test_losing_which_values_are_missing_is_a_warning(column):
    artifact = FITSArtifact.make_empty()
    with pytest.warns(UserWarning, match="'tbl': FITS does not keep which .* 'c'"):
        artifact.add_table(Table({"c": column}), "tbl")


def test_losing_spaces_at_the_end_of_text_is_a_warning():
    artifact = FITSArtifact.make_empty()
    with pytest.warns(UserWarning, match="'tbl': FITS does not keep .* column 's'"):
        artifact.add_table(Table({"s": ["a ", "b"], "t": [" a", "b"]}), "tbl")


def test_reading_an_item_as_the_wrong_kind_is_an_error():
    artifact = FITSArtifact.make_empty()
    artifact.add_table(_table(), "tbl")
    artifact.add_dense_array(np.ones(3), "arr")
    with pytest.raises(TypeError, match="is a table"):
        artifact["tbl"].as_array()
    with pytest.raises(TypeError, match="is an array"):
        artifact["arr"].as_table()


def test_add_data_chooses_by_type():
    artifact = FITSArtifact.make_empty()
    artifact.add_data(_table(), "tbl", {"GAIN": 1.5})
    artifact.add_data(np.ones(3), "arr")
    assert artifact["tbl"].as_table().colnames == _table().colnames
    assert artifact["tbl"].metadata["GAIN"] == 1.5
    np.testing.assert_array_equal(artifact["arr"].as_array(), np.ones(3))
    with pytest.raises(TypeError, match="'text': cannot store a str"):
        artifact.add_data("abc", "text")


def test_headers_say_not_to_edit_them(tmp_path):
    path = tmp_path / "a.fits"
    artifact = FITSArtifact.make_empty()
    artifact.add_table(_table(), "tbl")
    artifact.add_dense_array(np.ones(3), "arr")
    artifact.save(path)

    # the note is not repeated when a loaded table is stored again
    resaved = FITSArtifact.make_empty()
    resaved.add_table(FITSArtifact.load(path)["tbl"].as_table(), "tbl")
    resaved.save(tmp_path / "b.fits")

    for file, name in [(path, "tbl"), (path, "arr"), (tmp_path / "b.fits", "tbl")]:
        comments = " ".join(fits.getheader(file, name)["COMMENT"])
        assert comments.count("Do not edit this header by hand") == 1


def test_iterating_over_tables_or_arrays(tmp_path):
    artifact = FITSArtifact.make_empty()
    artifact.add_data(np.ones((2, 3)), "arr")
    artifact.add_data(_table(), "tbl")

    loaded = _save_and_load(artifact, tmp_path / "a.fits")
    assert [name for name, _ in loaded] == ["ARR", "TBL"]
    assert [name for name, _ in loaded.dense_arrays()] == ["ARR"]
    assert [name for name, _ in loaded.tables()] == ["TBL"]


@pytest.mark.parametrize(
    "name",
    ["a.fits", "a.FITS", "a.b.fits.gz", "a.fits.fz", "https://example.org/data/a.fit"],
)
def test_fits_names_are_identified_without_opening_them(name):
    assert FITSArtifact.identify_from_location(name) is True


@pytest.mark.parametrize("name", ["a.dat", "a", "a.gz", "fits"])
def test_other_names_might_still_be_fits(name):
    assert FITSArtifact.identify_from_location(name) is None


@pytest.mark.parametrize("name", ["a.fits", "a.fits.gz", "a.dat"])
def test_fits_files_are_identified_by_their_contents(tmp_path, name):
    path = tmp_path / name
    artifact = FITSArtifact.make_empty()
    artifact.add_dense_array(np.ones(3), "arr")
    artifact.save(path)
    assert FITSArtifact.identify(path) is True
    loaded = FITSArtifact.identify_and_load(path)
    np.testing.assert_array_equal(loaded["arr"].as_array(), np.ones(3))


@pytest.mark.parametrize("contents", [b"", b"not a FITS file" * 1000])
def test_other_files_are_not_identified_as_fits(tmp_path, contents):
    path = tmp_path / "a.fits"
    path.write_bytes(contents)
    assert FITSArtifact.identify(path) is False
    assert FITSArtifact.identify_and_load(path) is None


def test_identifying_a_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        FITSArtifact.identify(tmp_path / "a.fits")
    with pytest.raises(FileNotFoundError):
        FITSArtifact.identify_and_load(tmp_path / "a.fits")


def test_loading_an_artifact_of_unknown_type(tmp_path):
    FITSArtifact.make_empty().save(tmp_path / "a.fits")
    FITSArtifact.make_empty().save(tmp_path / "a.dat")
    assert isinstance(identify_and_load_artifact(tmp_path / "a.fits"), FITSArtifact)
    with pytest.raises(ValueError, match="location_only_checks=False"):
        identify_and_load_artifact(tmp_path / "a.dat")
    loaded = identify_and_load_artifact(tmp_path / "a.dat", location_only_checks=False)
    assert isinstance(loaded, FITSArtifact)


def test_load_options_are_passed_on_when_identifying(tmp_path):
    path = tmp_path / "a.fits"
    FITSArtifact.make_empty().save(path)
    artifact = identify_and_load_artifact(path, readonly=False)
    artifact.add_dense_array(np.ones(3), "arr")
    artifact.save(allow_overwrite=True)
    assert "arr" in FITSArtifact.load(path)


def test_loading_a_file_of_no_known_type_is_an_error(tmp_path):
    path = tmp_path / "a.fits"
    path.write_text("not a FITS file")
    with pytest.raises(ValueError, match="could not identify"):
        identify_and_load_artifact(path, location_only_checks=False)


@pytest.mark.parametrize("dtype", ["i2", "u2", "f4"])
def test_compressed_fits_images_can_be_read(tmp_path, dtype):
    path = tmp_path / "a.fits.fz"
    array = np.arange(10000, dtype=dtype).reshape(100, 100)
    header = fits.Header({"GAIN": 1.5})
    # quantize_level=0 makes the compression of floats lossless
    hdu = fits.CompImageHDU(
        array, header, name="arr", compression_type="GZIP_1", quantize_level=0
    )
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)

    loaded = identify_and_load_artifact(path)
    np.testing.assert_array_equal(loaded["arr"].as_array(), array)
    assert loaded.full_metadata_nested == {"ARR": {"GAIN": 1.5}}
    assert [name for name, _ in loaded.dense_arrays()] == ["ARR"]

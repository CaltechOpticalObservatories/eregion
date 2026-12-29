import numpy as np
import pytest
from astropy.io import fits

from eregion.io.binary_artifact import get_available_artifact_plugins
from eregion.io.fits_artifact import FITSArtifact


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

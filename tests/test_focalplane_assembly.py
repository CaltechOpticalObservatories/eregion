"""
Focal-plane assembly: where each detector's pixels land in the mosaic, and which way up.

`FocalPlaneImage.construct_focal_plane_image` places a tile with
``slc = {'y': slice(y_min, y_max - 1), ...}`` because xarray's `.loc` includes the stop.
The coordinate fingerprint pins that offset down: if the `- 1` were wrong, a row would
repeat or be dropped and the decoded corners would say so.
"""
from __future__ import annotations

import numpy as np
import pytest

from eregion.core.image_operations import flip_and_rotate
from eregion.tasks.imagegen import AssembleFocalPlane
from tests.synthetic import build as B, detector as D, frames as F

#: name -> the numpy transform that matches the detector's focal_plane_position.
ORIENTATIONS = {
    "fp_plain": lambda a: a,
    "fp_flipx": np.fliplr,
    "fp_flipy": np.flipud,
    "fp_rot90": lambda a: np.rot90(a, 1),
}


@pytest.fixture(scope="module")
def mosaic(tmp_path_factory):
    """Four square tiles assembled into one focal plane, with fingerprint pixels."""
    build = D.focal_plane_tiles(square=True)
    info = B.build_dataset(tmp_path_factory.mktemp("fp"), build, pattern="coords", plan=B.ONE_BIAS)
    images = B.load_images(build, info["raw"])
    result = AssembleFocalPlane(num_detectors=4).run(from_images=images, groupby_keys=["type", "exptime"])
    return build, result.data[0]


def test_every_tile_is_placed_and_oriented_as_configured(mosaic):
    build, fp = mosaic
    arr = fp.dataset["data"].values
    table = fp.table.set_index("det_id")
    tile = F.coord_frame((D.FP_TILE, D.FP_TILE))

    assert arr.shape == (2 * D.FP_TILE, 2 * D.FP_TILE)
    assert set(table.index) == set(ORIENTATIONS)

    for det in build.detectors:
        row = table.loc[det.name]
        placed = arr[row["y_min"]:row["y_max"], row["x_min"]:row["x_max"]]
        expected = ORIENTATIONS[det.name](tile)
        assert placed.shape == expected.shape, det.name
        assert np.array_equal(placed, expected), (
            f"{det.name} at y{row['y_min']}:{row['y_max']} x{row['x_min']}:{row['x_max']} "
            f"is not the configured orientation"
        )


def test_tiles_cover_the_mosaic_without_gap_or_overlap(mosaic):
    build, fp = mosaic
    table = fp.table
    covered = np.zeros(fp.dataset["data"].shape, dtype=int)
    for _, row in table.iterrows():
        covered[row["y_min"]:row["y_max"], row["x_min"]:row["x_max"]] += 1
    assert covered.min() == 1, f"{int((covered == 0).sum())} mosaic pixels were never written"
    assert covered.max() == 1, f"{int((covered > 1).sum())} mosaic pixels were written twice"


def test_placement_matches_the_configured_millimetre_centres(mosaic):
    build, fp = mosaic
    table = fp.table.set_index("det_id")
    for det in build.detectors:
        row = table.loc[det.name]
        # construct_focal_plane_image computes int(cen / pixel_size - size / 2)
        assert row["x_min"] == int(det.x_cen / D.PIXEL_SIZE - det.x_size / 2), det.name
        assert row["y_min"] == int(det.y_cen / D.PIXEL_SIZE - det.y_size / 2), det.name


def test_flip_and_rotate_agrees_with_numpy():
    a = F.coord_frame((8, 8))
    assert np.array_equal(flip_and_rotate(a, angle=0), a)
    assert np.array_equal(flip_and_rotate(a, angle=0, flip_x=True), np.fliplr(a))
    assert np.array_equal(flip_and_rotate(a, angle=0, flip_y=True), np.flipud(a))
    assert np.array_equal(flip_and_rotate(a, angle=90), np.rot90(a, 1))
    assert np.array_equal(flip_and_rotate(a, angle=270), np.rot90(a, 3))
    with pytest.raises(ValueError, match="multiple of 90"):
        flip_and_rotate(a, angle=45)


def test_rotating_a_non_square_tile_is_rejected(tmp_path):
    """
    Documented limitation, not a passing feature.

    A 90 degree rotation transposes the tile, but `construct_focal_plane_image` sizes the
    destination slice from `properties.x_size`/`y_size`, which it does not swap. The
    assignment therefore fails. Raising is the right outcome -- the pixels are not placed
    wrongly -- but the error surfaces as a raw numpy broadcast message that names neither
    the detector nor the rotation, so a user has to work back to the cause themselves.
    """
    build = D.focal_plane_tiles(square=False)
    info = B.build_dataset(tmp_path, build, pattern="coords", plan=B.ONE_BIAS)
    images = B.load_images(build, info["raw"])
    with pytest.raises(ValueError, match="could not broadcast"):
        AssembleFocalPlane(num_detectors=4).run(from_images=images, groupby_keys=["type", "exptime"])

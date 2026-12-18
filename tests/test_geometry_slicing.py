"""
Geometry and slicing, checked exactly rather than statistically.

Frames carry a coordinate fingerprint (`tests.synthetic.frames.coord_frame`), so every
assertion here names the pixel that moved instead of reporting a mean that drifted.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.synthetic import build as B, detector as D, frames as F, regions as R


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    """Every builder, written once with the coordinate fingerprint and loaded."""
    made = {}
    for label, builder in D.ALL_BUILDERS.items():
        out = tmp_path_factory.mktemp(label)
        b = builder()
        info = B.build_dataset(out, b, pattern="coords", plan=B.ONE_BIAS)
        made[label] = {"build": b, "images": B.load_images(b, info["raw"]), **info}
    return made


def outputs_of(datasets, label):
    """:return: list of (detector name, output id, Output) for one builder."""
    return [(img.meta.name, oid, out)
            for img in datasets[label]["images"] for oid, out in img.outputs.items()]


# ------------------------------------------------------------------ A.1 fingerprint

def test_coord_frame_round_trips():
    frame = F.coord_frame((256, 160))
    rows, cols = F.decode_coord(frame)
    assert rows[0, 0] == 0 and cols[0, 0] == 0
    assert rows[255, 159] == 255 and cols[255, 159] == 159
    assert np.array_equal(rows, np.arange(256)[:, None].repeat(160, axis=1))
    assert np.array_equal(cols, np.arange(160)[None, :].repeat(256, axis=0))


def test_coord_frame_refuses_ambiguous_shapes():
    # DEIMOS outputs are 1094 wide, past the 1000 multiplier; the encoding must say so
    # rather than silently fold the column into the row.
    with pytest.raises(ValueError, match="cols <"):
        F.coord_frame((10, F.COORD_MULTIPLIER))


def test_fingerprint_survives_the_fits_round_trip(datasets):
    for _, oid, out in outputs_of(datasets, "two_channel"):
        rows, cols = F.decode_coord(out.get_var("data").values)
        assert rows.min() == 0 and rows.max() == 255, oid
        assert cols.min() == 0 and cols.max() == 159, oid


# ------------------------------------------------------------------ A.2 partition

@pytest.mark.parametrize("label", sorted(D.ALL_BUILDERS))
def test_regions_partition_the_output(datasets, label):
    for det, oid, out in outputs_of(datasets, label):
        report = R.partition_report(out)
        failed = {k: v["detail"] for k, v in report["checks"].items() if not v["ok"]}
        assert not failed, f"{label}/{det}/{oid}: {failed} (sizes {report['sizes']})"


@pytest.mark.parametrize("label", sorted(D.ALL_BUILDERS))
def test_no_region_is_unexpectedly_empty(datasets, label):
    # _between() returning an empty slice is the quiet failure this guards: the region
    # contributes nothing and every statistic over it is silently computed on nothing.
    for det, oid, out in outputs_of(datasets, label):
        for name in ("full", "image"):
            assert R.region_pixels(out, name), f"{label}/{det}/{oid}: '{name}' is empty"


@pytest.fixture(scope="module")
def region_datasets(tmp_path_factory):
    """Every builder, written with one constant per region."""
    made = {}
    for label, builder in D.ALL_BUILDERS.items():
        out = tmp_path_factory.mktemp(f"{label}_regions")
        b = builder()
        info = B.build_dataset(out, b, pattern="regions", plan=B.ONE_BIAS)
        made[label] = {"build": b, "images": B.load_images(b, info["raw"]), **info}
    return made


@pytest.mark.parametrize("label", sorted(D.ALL_BUILDERS))
def test_each_region_reads_back_only_its_own_constant(region_datasets, label):
    # The harness paints the regions from its own geometry (build._gap); eregion reads them
    # back through region_slicer/_between. The two derivations are independent, so a
    # direction or off-by-one mistake on either side shows up here as a mixed region
    # instead of quietly weakening every statistical check downstream.
    for det, oid, out in outputs_of(region_datasets, label):
        for name, want in F.REGION_VALUES.items():
            if name != "image" and R.declared_empty(out, name):
                continue  # declared but degenerate; nothing was painted
            got = np.unique(np.asarray(out.get_var("data", region=name)))
            assert got.tolist() == [want], f"{label}/{det}/{oid}/{name}: holds {got.tolist()}, want [{want}]"


# ------------------------------------------------------------------ A.3 parallel_axis x

def test_parallel_axis_x_swaps_the_scanned_axes(datasets):
    _, _, out = outputs_of(datasets, "parallel_axis_x")[0]
    assert out.parallel_axis == "x"
    assert out.serial_axis == "y"
    assert out.parallel_axint == 1 and out.serial_axint == 0
    # serial scans must now cut across rows, parallel scans across columns
    assert R.scanned_dim(out, "serial_prescan") == "y"
    assert R.scanned_dim(out, "parallel_overscan") == "x"
    rows = {p[0] for p in R.region_pixels(out, "serial_prescan")}
    cols = {p[1] for p in R.region_pixels(out, "parallel_overscan")}
    assert rows == set(range(0, 20))
    assert cols == set(range(140, 160))


# ------------------------------------------------------------------ A.4 readout order

@pytest.mark.parametrize("label", ["two_channel", "four_corner"])
def test_image_region_starts_at_the_amplifier(datasets, label):
    for det, oid, out in outputs_of(datasets, label):
        order = R.readout_order(out)
        assert order["ok"], (
            f"{label}/{det}/{oid}: image starts at {order['actual']}, expected "
            f"{order['expected']} for readout pixel {order['readout_pixel']}"
        )


def test_reversed_output_returns_columns_descending(datasets):
    out = dict((oid, o) for _, oid, o in outputs_of(datasets, "two_channel"))["chan_2"]
    xs = [int(v) for v in out.get_var("data", region="image")["x"].values]
    assert xs == sorted(xs, reverse=True), "a right-hand amplifier must read right to left"
    assert xs[0] == 299 and xs[-1] == 180


# ------------------------------------------------------------------ A.5 set_var round trip

@pytest.mark.parametrize("region", ["serial_overscan", "parallel_overscan", "image"])
def test_set_var_writes_only_its_region(tmp_path, region):
    b = D.two_channel()
    info = B.build_dataset(tmp_path, b, pattern="coords", plan=B.ONE_BIAS)
    img = B.load_images(b, info["raw"])[0]
    out = img.outputs["chan_2"]

    before = out.get_var("data").values.copy()
    target = R.region_pixels(out, region)
    sentinel = -1.0  # fingerprints are all >= 0, so any change is visible
    out.set_var("data", np.full(out.get_var("data", region=region).shape, sentinel), region=region)
    after = out.get_var("data").values

    ys = [int(v) for v in out.get_var("data")["y"].values]
    xs = [int(v) for v in out.get_var("data")["x"].values]
    changed = {(ys[i], xs[j]) for i, j in zip(*np.nonzero(before != after))}
    assert changed == target, (
        f"{len(changed - target)} pixels changed outside '{region}', "
        f"{len(target - changed)} inside it did not"
    )


def test_set_var_writes_a_mask_over_a_region(tmp_path):
    b = D.two_channel()
    info = B.build_dataset(tmp_path, b, pattern="coords", plan=B.ONE_BIAS)
    img = B.load_images(b, info["raw"])[0]
    out = img.outputs["chan_1"]

    shape = out.get_var("data", region="serial_overscan").shape
    out.set_var("probe_mask", np.ones(shape, dtype=bool), region="serial_overscan")

    assert "probe_mask" in img.mask_names
    flagged = out.get_var("probe_mask").values
    assert flagged.sum() == len(R.region_pixels(out, "serial_overscan"))
    assert out.get_var("probe_mask", region="serial_overscan").values.all()
    assert not out.get_var("probe_mask", region="image").values.any()


# ------------------------------------------------------------------ A.6 ext vs data slice

def test_output_reads_the_declared_window_of_a_larger_extension(datasets):
    spec = datasets["decoupled_ext"]["build"].detectors[0].outputs[0]
    _, _, out = outputs_of(datasets, "decoupled_ext")[0]

    ext = F.coord_frame(datasets["decoupled_ext"]["build"].detectors[0].ext_shapes[1])
    rows, cols = B.normalize(spec.ext_slice[0]), B.normalize(spec.ext_slice[1])
    expected = ext[rows, cols]

    assert np.array_equal(out.get_var("data").values, expected)
    # and the fingerprint proves it is the interior window, not the extension's corner
    r, c = F.decode_coord(out.get_var("data").values)
    assert (r.min(), r.max()) == (30, 285)
    assert (c.min(), c.max()) == (25, 184)


# ------------------------------------------------------------------ A.7 mask x region

def test_mask_and_region_intersect_correctly(tmp_path):
    b = D.two_channel()
    info = B.build_dataset(tmp_path, b, pattern="coords", plan=B.ONE_BIAS)
    img = B.load_images(b, info["raw"])[0]
    out = img.outputs["chan_1"]

    # a block straddling the image/serial-overscan boundary at x = 140
    mask = np.zeros(img.shape, dtype=bool)
    mask[100:110, 130:150] = True
    img.set_var("block_mask", mask)

    image_px = R.region_pixels(out, "image")
    over_px = R.region_pixels(out, "serial_overscan")
    blocked = {(y, x) for y in range(100, 110) for x in range(130, 150)}
    assert blocked & image_px and blocked & over_px, "the block must straddle the boundary"

    masked = out.get_masked("data", masks="combined", region="image")
    assert masked.mask.sum() == len(blocked & image_px)
    assert masked.count() == len(image_px) - len(blocked & image_px)

    # a reduction over the region must ignore exactly those pixels
    kept = np.array(sorted(y * F.COORD_MULTIPLIER + x for (y, x) in image_px - blocked))
    assert out.reduce("mean", region="image") == pytest.approx(kept.mean(), rel=1e-9)

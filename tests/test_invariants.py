"""
Properties that must hold however the modules are reshaped.

These are the specification, not a golden master: nothing here pins a stored number, so an
intentional refactor does not need re-baselining. Read them together with
`test_api_surface.py` -- API clean but invariants failing means the maths moved under a
stable surface, which is the case a pure API diff cannot see.

Each assertion reports the measured value, so a failure names the physical property that
broke rather than a line number.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.image_helpers import make_image
from tests.synthetic import build as B, detector as D, frames as F, pipeline as P


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """One PTC run over realistic noise frames, shared by the statistical invariants."""
    build = D.two_channel()
    info = B.build_dataset(tmp_path_factory.mktemp("inv"), build, pattern="noise")
    images = B.load_images(build, info["raw"])
    return P.ptc_chain(images)


# ------------------------------------------------------------------ photon transfer

def test_gain_is_recovered_from_the_brightest_flats(chain):
    got = P.recovered_gain(chain["table"])
    assert len(got) == 2, f"expected both channels, got {list(got.index)}"
    for output, gain in got.items():
        assert gain == pytest.approx(F.GAIN, abs=0.25), (
            f"{output}: recovered {gain:.3f} e-/ADU, injected {F.GAIN}"
        )


def test_variance_is_linear_in_signal(chain):
    for output, fit in P.ptc_linearity(chain["table"]).items():
        assert fit["r_squared"] > 0.999, f"{output}: R^2 {fit['r_squared']:.5f}"
        assert fit["gain_from_slope"] == pytest.approx(F.GAIN, abs=0.25), (
            f"{output}: slope gives gain {fit['gain_from_slope']:.3f}, injected {F.GAIN}"
        )


def test_read_noise_is_recovered_from_a_bias_pair(chain):
    biases = [im for im in chain["biases"]]
    assert len(biases) >= 2
    for output in ("chan_1", "chan_2"):
        noise = P.read_noise_from_pair(biases[0], biases[1], output)
        assert noise == pytest.approx(F.READ_NOISE, rel=0.1), (
            f"{output}: {noise:.3f} e-, injected {F.READ_NOISE}"
        )


# ------------------------------------------------------------------ preprocessing

def test_overscan_subtraction_zeroes_the_overscan(chain):
    for image in chain["biases"]:
        for output_id, output in image.outputs.items():
            mean = float(output.get_var("data", region="serial_overscan").mean())
            assert mean == pytest.approx(0.0, abs=0.5), (
                f"{image.meta.name}/{output_id}: overscan mean {mean:.3f} after subtraction"
            )


def test_master_bias_averages_noise_down(chain):
    n = len(chain["biases"])
    assert n >= 4, f"need several biases to see the sqrt(N) fall, have {n}"
    master = chain["master"].master_bias[0]
    for output_id in ("chan_1", "chan_2"):
        single = float(np.std(chain["biases"][0].outputs[output_id]
                              .get_var("data", region="image").values))
        combined = float(np.std(master.outputs[output_id]
                                .get_var("data", region="image").values))
        # a median of N frames, so the fall is near but not exactly sqrt(N)
        assert combined == pytest.approx(single / np.sqrt(n), rel=0.35), (
            f"{output_id}: {combined:.4f} ADU from {n} frames, single frame {single:.4f}, "
            f"expected about {single / np.sqrt(n):.4f}"
        )


def test_preprocessing_preserves_shape(chain):
    original = {im.meta.name: im.shape for im in chain["raw_flats"]}
    for step in ("flats", "masked", "subtracted"):
        for image in chain[step]:
            assert image.shape == original[image.meta.name], (
                f"{step} changed {image.meta.name} from {original[image.meta.name]} "
                f"to {image.shape}"
            )


# ------------------------------------------------------------------ datamodel algebra

def test_output_arithmetic_round_trips():
    # Output arithmetic mutates in place and returns the output
    image = make_image(seed=3)
    output = image.outputs["A"]
    before = output.get_var("data").values.copy()

    output.add(5.0).subtract(5.0)
    assert np.allclose(output.get_var("data").values, before, atol=1e-9), "(a + b) - b != a"

    output.multiply(2.0).divide(2.0)
    assert np.allclose(output.get_var("data").values, before, atol=1e-9), "a * 2 / 2 != a"


def test_detimage_arithmetic_is_not_in_place():
    image = make_image(seed=3)
    before = image.get_var("data").values.copy()
    doubled = image * 2
    assert np.allclose(image.get_var("data").values, before), "operator mutated the original"
    assert np.allclose(doubled.get_var("data").values, before * 2)


def test_reductions_agree_with_numpy_on_the_same_masked_array():
    image = make_image(seed=5, mask_pixel=(2, 3))
    output = image.outputs["A"]
    for region in ("full", "image", "serial_overscan"):
        masked = output.get_masked("data", masks="combined", region=region)
        if masked.count() == 0:
            continue
        for stat, numpy_fn in (("mean", np.ma.mean), ("median", np.ma.median), ("std", np.ma.std)):
            got = output.reduce(stat, region=region)
            want = float(numpy_fn(masked))
            assert float(got) == pytest.approx(want, rel=1e-9), (
                f"{region}/{stat}: reduce gave {got}, numpy gave {want}"
            )


def test_masked_pixels_are_excluded_from_reductions():
    image = make_image(seed=7, mask_pixel=(2, 3))
    output = image.outputs["A"]
    unmasked = output.get_var("data").values
    masked_mean = float(output.reduce("mean", region="full"))
    plain_mean = float(unmasked.mean())
    assert masked_mean != pytest.approx(plain_mean, rel=1e-12), (
        "the masked pixel made no difference, so the mask was ignored"
    )
    kept = output.get_masked("data", masks="combined", region="full")
    assert kept.count() == unmasked.size - 1

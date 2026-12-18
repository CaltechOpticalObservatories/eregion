"""
Performance and correctness regression tests for eregion.core.entropy.
    pytest tests/test_entropy_performance.py -m slow -v

The simulated image is Gaussian read noise rounded to whole ADU, so the entropy and the
bin width both have closed forms. The tests pin those values rather than only their sign:
`assert np.isfinite(h)` passes for 1e30, and `assert delta > 0` for anything positive, so
neither could fail short of the estimator returning a nan.
"""
import time
import warnings

import numpy as np
import pytest

from eregion.core.entropy import (
    differential_entropy_knn,
    optimal_bin_width,
    entropy_optimal_histogram,
)

IMAGE_SHAPE = (8192, 8192)  # ~67.1 million pixels
BIAS_LEVEL = 1000.0  # ADU
READ_NOISE = 5.0  # ADU, the sigma of the simulated Gaussian
QUANTISATION = 1.0  # the image is rounded to whole ADU
M = 2.5  # entropy scaling parameter, mid-range of Watts & Crow's 2 <= M <= 3

# Measured 3.9-4.6 s per test (Apple silicon, numpy 2.3.4), so these leave roughly 3x
# headroom for a slower runner. The previous 60 s / 90 s budgets were 13-20x the real
# runtime and could not have caught anything short of an order-of-magnitude regression.
KNN_BUDGET_S = 15
FULL_PIPELINE_BUDGET_S = 20

#: The knn estimate landed within 0.04-0.2% of the analytic value for the seeds used here.
#: 1% absorbs a different RNG stream or platform while still failing a broken estimator.
RTOL = 0.01


def _simulated_detector_image(rng):
    """
    :param rng: np.random.Generator
    :return: np.ndarray, Gaussian read noise on a bias level, rounded to whole ADU.
    """
    return np.round(rng.normal(BIAS_LEVEL, READ_NOISE, size=IMAGE_SHAPE))


def _analytic_entropy_bits(sigma: float = READ_NOISE) -> float:
    """
    Differential entropy of a Gaussian, in bits: h = log2(sigma * sqrt(2 * pi * e)).

    :param sigma: standard deviation of the distribution.
    :return: entropy in bits.
    """
    return float(np.log2(sigma * np.sqrt(2 * np.pi * np.e)))


def _analytic_bin_width(n: int, m: float = M, sigma: float = READ_NOISE) -> float:
    """
    Watts & Crow Eqs. 9-10 evaluated in closed form: Delta = 2**h * N**(-1/M), with h the
    analytic Gaussian entropy instead of the nearest-neighbour estimate.

    :param n: number of samples.
    :param m: entropy scaling parameter.
    :param sigma: standard deviation of the underlying Gaussian.
    :return: expected bin width.
    """
    return float(2 ** _analytic_entropy_bits(sigma) * n ** (-1 / m))


@pytest.mark.slow
def test_differential_entropy_knn_performance_on_8k_image():
    rng = np.random.default_rng(0)
    image = _simulated_detector_image(rng)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        h = differential_entropy_knn(image, dither=True, rng=rng)
    elapsed = time.perf_counter() - t0

    expected = _analytic_entropy_bits()
    assert h == pytest.approx(expected, rel=RTOL), (
        f"differential_entropy_knn gave {h:.4f} bits, analytic value for "
        f"N(mu, {READ_NOISE}) is {expected:.4f}"
    )
    assert elapsed < KNN_BUDGET_S, f"differential_entropy_knn took {elapsed:.1f}s on an 8k x 8k image (budget {KNN_BUDGET_S}s)"


@pytest.mark.slow
def test_entropy_optimal_histogram_performance_on_8k_image():
    rng = np.random.default_rng(1)
    image = _simulated_detector_image(rng)
    n = image.size

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = entropy_optimal_histogram(image, M=M, dither=True, rng=rng)
    elapsed = time.perf_counter() - t0

    assert result["counts"].sum() == n, "the histogram edges dropped samples"
    expected_width = _analytic_bin_width(n)
    assert result["bin_width"] == pytest.approx(expected_width, rel=RTOL), (
        f"bin width {result['bin_width']:.5f}, analytic {expected_width:.5f}"
    )

    # `dither` reaches differential_entropy_knn only, so the bin width is derived from
    # dithered data while the histogram bins the image as given -- still quantised to
    # whole ADU. Delta comes out ~65x finer than that step, so every distinct pixel value
    # gets a bin to itself, most bins stay empty (efficiency ~0.006, M_bin ~5.9 against
    # the 2.5 asked for), and the histogram entropy is that of the quantised Gaussian:
    # h - log2(QUANTISATION) = h. These two assertions pin that behaviour; dithering
    # before the histogram would raise the entropy to h - log2(Delta) and fail them.
    assert result["bin_width"] < QUANTISATION
    assert (result["counts"] > 0).sum() == np.unique(image).size, (
        "a bin holds more than one distinct pixel value"
    )
    expected_entropy = _analytic_entropy_bits() - np.log2(QUANTISATION)
    assert result["entropy_bits"] == pytest.approx(expected_entropy, rel=RTOL), (
        f"histogram entropy {result['entropy_bits']:.4f} bits, expected "
        f"{expected_entropy:.4f} for a Gaussian quantised to {QUANTISATION} ADU"
    )

    assert elapsed < FULL_PIPELINE_BUDGET_S, (
        f"entropy_optimal_histogram took {elapsed:.1f}s on an 8k x 8k image "
        f"(budget {FULL_PIPELINE_BUDGET_S}s)"
    )


@pytest.mark.slow
def test_optimal_bin_width_performance_on_8k_image():
    rng = np.random.default_rng(2)
    image = _simulated_detector_image(rng)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        delta = optimal_bin_width(image, M=M, dither=True, rng=rng)
    elapsed = time.perf_counter() - t0

    expected = _analytic_bin_width(image.size)
    assert delta == pytest.approx(expected, rel=RTOL), (
        f"optimal_bin_width gave {delta:.5f}, analytic {expected:.5f}"
    )
    assert elapsed < KNN_BUDGET_S, f"optimal_bin_width took {elapsed:.1f}s on an 8k x 8k image (budget {KNN_BUDGET_S}s)"

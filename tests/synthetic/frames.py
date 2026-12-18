"""
Pixel-value patterns for synthetic FITS extensions.

`coord_frame` is the one that makes geometry assertions exact: every pixel states its own
position in the extension it lives in, so a mis-slice fails as a wrong coordinate rather
than as a mean that drifted.
"""
from __future__ import annotations

import numpy as np

#: Row multiplier of the coordinate fingerprint. A pixel at extension position (row, col)
#: holds ``row * COORD_MULTIPLIER + col``, so the column must be smaller than this.
COORD_MULTIPLIER = 1000

#: Largest fingerprint that float32 still holds exactly (2**24).
_FLOAT32_EXACT_MAX = 1 << 24

BIAS_LEVEL = 1000.0
READ_NOISE = 5.0
GAIN = 2.0
FLUX = 900.0

#: Value written into each named region by `region_frame`.
REGION_VALUES = {
    "serial_prescan": 1.0,
    "serial_overscan": 2.0,
    "parallel_prescan": 3.0,
    "parallel_overscan": 4.0,
    "image": 5.0,
}


def check_coord_capacity(shape: tuple[int, int]) -> None:
    """
    Raise if a fingerprint over this shape would be ambiguous or inexact in float32.

    :param shape: (rows, cols) of one extension.
    :raises ValueError: if the columns reach COORD_MULTIPLIER, or the largest fingerprint
        exceeds float32's exact-integer range.
    """
    rows, cols = shape
    if cols >= COORD_MULTIPLIER:
        raise ValueError(
            f"coord_frame needs cols < {COORD_MULTIPLIER}, got {cols}; raise COORD_MULTIPLIER "
            f"(DEIMOS outputs are 1094 wide, so 10000 would be needed there)"
        )
    largest = (rows - 1) * COORD_MULTIPLIER + (cols - 1)
    if largest >= _FLOAT32_EXACT_MAX:
        raise ValueError(
            f"largest fingerprint {largest} is not exact in float32 (limit {_FLOAT32_EXACT_MAX})"
        )


def coord_frame(shape: tuple[int, int], dtype=np.float32) -> np.ndarray:
    """
    A frame whose every pixel holds ``row * COORD_MULTIPLIER + col``, in the extension's
    own coordinates. Reading any region back and decoding it says exactly which extension
    pixels were read.

    :param shape: (rows, cols) of the extension.
    :param dtype: output dtype; float32 is exact for these values at test sizes.
    :return: array of the given shape.
    """
    check_coord_capacity(shape)
    rows, cols = shape
    return (np.arange(rows)[:, None] * COORD_MULTIPLIER + np.arange(cols)[None, :]).astype(dtype)


def decode_coord(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Invert `coord_frame`.

    :param values: fingerprint values.
    :return: (rows, cols) integer arrays of the extension positions they encode.
    """
    whole = np.rint(np.asarray(values)).astype(np.int64)
    return whole // COORD_MULTIPLIER, whole % COORD_MULTIPLIER


def region_frame(shape: tuple[int, int], regions: dict[str, tuple[slice, slice]],
                 fill: float = 0.0, dtype=np.float32) -> np.ndarray:
    """
    A frame holding a distinct constant per named region, for assertions that read better
    than coordinate arithmetic.

    :param shape: (rows, cols) of the extension.
    :param regions: {region name: (row slice, col slice)} in extension coordinates.
    :param fill: value for pixels no region covers.
    :param dtype: output dtype.
    :return: array of the given shape.
    """
    frame = np.full(shape, fill, dtype=dtype)
    for name, (rows, cols) in regions.items():
        if name not in REGION_VALUES:
            raise ValueError(f"unknown region '{name}', expected one of {sorted(REGION_VALUES)}")
        frame[rows, cols] = REGION_VALUES[name]
    return frame


def noise_frame(rng: np.random.Generator, shape: tuple[int, int], exptime: float,
                image_rows: slice, image_cols: slice, flux: float = FLUX,
                gain: float = GAIN, bias_level: float = BIAS_LEVEL,
                read_noise: float = READ_NOISE, dtype=np.float32) -> np.ndarray:
    """
    A realistic frame: bias plus read noise everywhere, shot-noisy signal in the image area
    only, so the scan regions stay signal free. This is what the PTC and invariant checks
    need; the gain is recoverable from a pair of these.

    :param rng: numpy Generator.
    :param shape: (rows, cols) of the extension.
    :param exptime: exposure time in seconds; 0.0 gives a bias frame.
    :param image_rows: rows of the light sensitive area, in extension coordinates.
    :param image_cols: columns of the light sensitive area, in extension coordinates.
    :param flux: illumination in e-/s.
    :param gain: e-/ADU.
    :param bias_level: ADU.
    :param read_noise: e-.
    :param dtype: output dtype.
    :return: array of the given shape, in ADU.
    """
    frame = bias_level + rng.normal(0.0, read_noise / gain, shape)
    if exptime > 0:
        signal_e = rng.poisson(flux * exptime, shape).astype(float)
        frame[image_rows, image_cols] += signal_e[image_rows, image_cols] / gain
    return frame.astype(dtype)

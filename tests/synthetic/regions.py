"""
Region bookkeeping for geometry checks: turn an output's named regions into sets of pixel
coordinates, and state the properties those sets must satisfy.

Working in coordinate sets rather than shapes is deliberate. A wrong-but-same-sized slice
passes a shape assertion and fails here, and an empty region names itself instead of
quietly contributing nothing to a mean.
"""
from __future__ import annotations

from typing import Any

SCAN_NAMES = ("serial_prescan", "serial_overscan", "parallel_prescan", "parallel_overscan")

#: Pixel coordinate, (y, x), in the parent DetImage's array.
Pixel = tuple[int, int]


def slicer_for(output, name: str, corner: bool = False) -> dict[str, slice]:
    """
    An output's slicer for a named region.

    :param output: an Output or CCDOutput.
    :param name: region name.
    :param corner: for scan regions on a CCDOutput, include the corners where the serial
        and parallel scans overlap. Ignored for 'full', 'image' and plain Outputs.
    :return: {dim: slice} in parent pixel coordinates.
    """
    if corner and name in SCAN_NAMES:
        return output.region_slicer(name, corner=True)
    return output.region_slicer(name)


def region_pixels(output, name: str, corner: bool = False) -> set[Pixel]:
    """
    The set of parent pixels a named region selects, read from the coordinates of the
    data it actually returns rather than from the slice arithmetic.

    :param output: an Output or CCDOutput.
    :param name: region name.
    :param corner: see `slicer_for`.
    :return: set of (y, x).
    """
    arr = output.get_var("data", region=slicer_for(output, name, corner))
    ys = [int(v) for v in arr["y"].values]
    xs = [int(v) for v in arr["x"].values]
    return {(y, x) for y in ys for x in xs}


def scanned_dim(output, name: str) -> str:
    """
    The dimension a scan region cuts across.

    :param output: a CCDOutput.
    :param name: scan region name.
    :return: 'y' or 'x'.
    """
    return output.serial_axis if name.startswith("serial") else output.parallel_axis


def declared_range(sl: slice) -> tuple[int, int] | None:
    """
    The first and last index a declared slice intends to select, inclusive, whichever
    direction it runs.

    :param sl: a declared scan slice.
    :return: (low, high) inclusive, or None when the slice is degenerate.
    """
    start, stop = sl.start or 0, sl.stop or 0
    if start == stop:
        return None
    return (stop + 1, start) if (sl.step or 1) < 0 else (start, stop - 1)


def declared_empty(output, name: str) -> bool:
    """
    Whether the config declares this scan as degenerate. configs/detectors/deimos_sci.yaml
    writes `parallel_prescan: !slice [0, 0]`, so an empty region is legitimate there and
    only an *undeclared* empty region is a fault.

    :param output: a CCDOutput.
    :param name: scan region name.
    :return: True if the declared slice selects nothing.
    """
    sl = getattr(output, name)
    start, stop = sl.start or 0, sl.stop or 0
    return start == stop


def partition_report(output) -> dict[str, Any]:
    """
    Check that an output's regions tile its full extent.

    The properties, all of which hold for any correct CCD layout:

    - every region is a subset of 'full';
    - 'image' is disjoint from every scan taken without corners;
    - those scans are pairwise disjoint;
    - 'image' together with the scans taken *with* corners covers 'full' exactly;
    - a scan is empty exactly when the config declares it degenerate.

    :param output: a CCDOutput.
    :return: {'checks': {name: {'ok': bool, 'detail': str}}, 'sizes': {region: int}}.
    """
    full = region_pixels(output, "full")
    image = region_pixels(output, "image")
    plain = {n: region_pixels(output, n) for n in SCAN_NAMES}
    cornered = {n: region_pixels(output, n, corner=True) for n in SCAN_NAMES}

    checks: dict[str, dict[str, Any]] = {}

    stray = {n: len(s - full) for n, s in {**plain, "image": image}.items() if s - full}
    checks["within_full"] = {"ok": not stray, "detail": f"outside 'full': {stray}" if stray
                             else f"all regions inside full ({len(full)} px)"}

    overlap = {n: len(image & s) for n, s in plain.items() if image & s}
    checks["image_disjoint_from_scans"] = {
        "ok": not overlap,
        "detail": f"image overlaps {overlap}" if overlap else "image meets no scan",
    }

    pairs = {f"{a}|{b}": len(plain[a] & plain[b])
             for i, a in enumerate(SCAN_NAMES) for b in SCAN_NAMES[i + 1:] if plain[a] & plain[b]}
    checks["scans_pairwise_disjoint"] = {
        "ok": not pairs, "detail": f"overlapping scan pairs {pairs}" if pairs else "scans are disjoint",
    }

    covered = image.union(*cornered.values()) if cornered else image
    missing, extra = full - covered, covered - full
    checks["covers_full"] = {
        "ok": not missing and not extra,
        "detail": (f"{len(missing)} px uncovered, {len(extra)} px outside full"
                   if (missing or extra) else f"image + cornered scans == full ({len(full)} px)"),
    }

    wrong = [n for n in SCAN_NAMES if (not plain[n]) != declared_empty(output, n)]
    checks["emptiness_matches_config"] = {
        "ok": not wrong,
        "detail": (f"regions whose emptiness disagrees with the config: {wrong}"
                   if wrong else "every scan is empty exactly when declared degenerate"),
    }

    # A boundary that moves by one still partitions cleanly, so the checks above cannot see
    # it. These two compare what the config asked for against what came back: a declared
    # index past the end of the array is silently clipped by xarray, costing a pixel.
    bounds = {dim: (min(v), max(v)) for dim, v in
              (("y", [p[0] for p in full]), ("x", [p[1] for p in full]))}
    out_of_bounds, wrong_width = {}, {}
    for name in SCAN_NAMES:
        rng = declared_range(getattr(output, name))
        if rng is None:
            continue
        dim = scanned_dim(output, name)
        low, high = bounds[dim]
        if rng[0] < low or rng[1] > high:
            out_of_bounds[name] = f"declared {rng} outside {dim} extent {(low, high)}"
        wanted = rng[1] - rng[0] + 1
        got = len({p[0 if dim == "y" else 1] for p in plain[name]})
        if got != wanted:
            wrong_width[name] = f"declared {wanted} px along {dim}, got {got}"

    checks["declared_in_bounds"] = {
        "ok": not out_of_bounds,
        "detail": str(out_of_bounds) if out_of_bounds else "every declared scan is inside the array",
    }
    checks["width_matches_declaration"] = {
        "ok": not wrong_width,
        "detail": str(wrong_width) if wrong_width else "every scan is as wide as declared",
    }

    sizes = {"full": len(full), "image": len(image)}
    sizes.update({n: len(s) for n, s in plain.items()})
    return {"checks": checks, "sizes": sizes}


def readout_order(output) -> dict[str, Any]:
    """
    Check that the 'image' region comes back in readout order: its first element must be
    the image pixel nearest the amplifier.

    `_between()` gives the slice a step of -1 when the prescan sits after the overscan, so
    a reversed amplifier returns its columns descending. A sign error there leaves the
    shape untouched and only shows up as the wrong starting corner.

    :param output: a CCDOutput.
    :return: {'ok': bool, 'actual': (y, x), 'expected': (y, x), 'readout_pixel': (y, x)}.
    """
    arr = output.get_var("data", region="image")
    actual = (int(arr["y"].values[0]), int(arr["x"].values[0]))
    ry, rx = output.readout_pixel
    ys, xs = [int(v) for v in arr["y"].values], [int(v) for v in arr["x"].values]
    expected = (min(ys, key=lambda y: abs(y - ry)), min(xs, key=lambda x: abs(x - rx)))
    return {"ok": actual == expected, "actual": actual, "expected": expected,
            "readout_pixel": (ry, rx)}

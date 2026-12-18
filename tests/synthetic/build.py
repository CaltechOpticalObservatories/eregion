"""
Turn a `detector.Build` into files on disk: the detector config plus FITS frames whose
extensions carry the chosen pixel pattern.

Scan regions are declared in DetImage array coordinates, but frames are written in each
extension's own coordinates, so the writers map between the two with `to_ext_slice`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
from astropy.io import fits

from tests.synthetic import frames as F
from tests.synthetic.detector import Build, OutputSpec

#: (image type, exposure time, how many) for a PTC-shaped set of frames.
DEFAULT_PLAN: tuple[tuple[str, float, int], ...] = (
    ("bias", 0.0, 4),
    ("flat", 0.5, 2),
    ("flat", 1.0, 2),
    ("flat", 2.0, 2),
    ("flat", 4.0, 2),
)


def normalize(sl: slice) -> slice:
    """
    The same pixels as `sl`, as a forward half-open slice. A readout-order slice runs
    backwards (step -1, start above stop), which selects the same set in a different order;
    for writing pixel values the order is irrelevant and the forward form is easier to map.

    :param sl: slice with step 1 or -1.
    :return: equivalent slice with step 1.
    """
    if sl.step is not None and sl.step < 0:
        return slice(sl.stop + 1, sl.start + 1)
    return slice(sl.start, sl.stop)


def to_ext_slice(data_sl: slice, out: OutputSpec, axis: int) -> slice:
    """
    Map a slice given in DetImage array coordinates into the extension's own coordinates.

    :param data_sl: slice in DetImage coordinates.
    :param out: the output whose ext_slice/data_slice define the mapping.
    :param axis: 0 for y, 1 for x.
    :return: forward slice in extension coordinates.
    """
    data_ref, ext_ref = normalize(out.data_slice[axis]), normalize(out.ext_slice[axis])
    want = normalize(data_sl)
    shift = ext_ref.start - data_ref.start
    return slice(want.start + shift, want.stop + shift)


def _gap(pre: slice, over: slice, lo: int, hi: int) -> slice:
    """
    The span between a prescan and an overscan, in the same coordinates they are given in.

    The two scans sit at opposite ends of the axis, but which end each takes depends on the
    readout direction: a right-hand amplifier has its prescan at the high indices. Compare
    their positions rather than assuming an order, which is what `_between()` in
    datamodels/output.py does with the slice step.

    :param pre: normalized prescan.
    :param over: normalized overscan.
    :param lo: first index of the axis.
    :param hi: one past the last index of the axis.
    :return: the span between them.
    """
    pre_empty, over_empty = pre.start == pre.stop, over.start == over.stop
    if pre_empty and over_empty:
        return slice(lo, hi)
    if pre_empty:  # only one scan on this axis; the image takes the rest
        return slice(over.stop, hi) if over.start == lo else slice(lo, over.start)
    if over_empty:
        return slice(pre.stop, hi) if pre.start == lo else slice(lo, pre.start)
    return slice(pre.stop, over.start) if pre.stop <= over.start else slice(over.stop, pre.start)


def _image_box(out: OutputSpec) -> tuple[slice, slice]:
    """
    The light sensitive area of an output, in extension coordinates: between the pre- and
    overscans on each axis.

    :param out: the output.
    :return: (row slice, column slice) in extension coordinates.
    """
    axes = {"parallel": 0 if out.parallel_axis == "y" else 1}
    axes["serial"] = 1 - axes["parallel"]
    box: dict[int, slice] = {}
    for kind, axis in axes.items():
        bounds = normalize(out.data_slice[axis])
        gap = _gap(normalize(getattr(out, f"{kind}_prescan")),
                   normalize(getattr(out, f"{kind}_overscan")),
                   bounds.start, bounds.stop)
        box[axis] = to_ext_slice(gap, out, axis)
    return box[0], box[1]


def make_frame(pattern: str, shape: tuple[int, int], outs: Iterable[OutputSpec],
               exptime: float, rng: np.random.Generator | None) -> np.ndarray:
    """
    One extension's pixel values.

    :param pattern: 'coords', 'regions' or 'noise'.
    :param shape: (rows, cols) of the extension.
    :param outs: the outputs reading this extension.
    :param exptime: exposure time, for 'noise'.
    :param rng: numpy Generator, required for 'noise'.
    :return: array of the given shape.
    :raises ValueError: on an unknown pattern.
    """
    outs = list(outs)
    if pattern == "coords":
        return F.coord_frame(shape)
    if pattern == "regions":
        regions: dict[str, tuple[slice, slice]] = {}
        for out in outs:
            for name in ("serial_prescan", "serial_overscan", "parallel_prescan", "parallel_overscan"):
                sl = getattr(out, name)
                if normalize(sl).start == normalize(sl).stop:
                    continue  # declared but degenerate
                axis = 0 if name.startswith("parallel") == (out.parallel_axis == "y") else 1
                box = list(_image_box(out))
                box[axis] = to_ext_slice(sl, out, axis)
                regions[name] = (box[0], box[1])
            regions["image"] = _image_box(out)
        return F.region_frame(shape, regions)
    if pattern == "noise":
        if rng is None:
            raise ValueError("the 'noise' pattern needs an rng")
        rows, cols = _image_box(outs[0])
        return F.noise_frame(rng, shape, exptime, rows, cols)
    raise ValueError(f"unknown pattern '{pattern}', expected coords, regions or noise")


def write_frames(raw: Path, build: Build, pattern: str = "coords",
                 plan: tuple[tuple[str, float, int], ...] = DEFAULT_PLAN,
                 seed: int = 11) -> list[Path]:
    """
    Write one FITS file per detector per exposure, each with one image extension per
    ext_id the detector declares.

    :param raw: directory to write into, created if missing.
    :param build: the detector build.
    :param pattern: pixel pattern, see `make_frame`.
    :param plan: (image type, exposure time, count) triples.
    :param seed: RNG seed, used by the 'noise' pattern.
    :return: the paths written.
    """
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written: list[Path] = []
    for imtype, exptime, count in plan:
        for seq in range(count):
            for det in build.detectors:
                phdr = fits.Header()
                phdr["IMAGETYP"] = imtype
                phdr["EXPTIME"] = exptime
                phdr["SEQNUM"] = seq
                hdus: list[fits.hdu.base.ExtensionHDU] = [fits.PrimaryHDU(header=phdr)]
                for ext_id in sorted(det.ext_shapes, key=str):
                    outs = [o for o in det.outputs if o.ext_id == ext_id]
                    data = make_frame(pattern, det.ext_shapes[ext_id], outs, exptime, rng)
                    hdr = fits.Header()
                    hdr["EXTNAME"] = str(ext_id)
                    hdr["IMAGETYP"] = imtype
                    hdr["EXPTIME"] = exptime
                    hdus.append(fits.ImageHDU(data=data, header=hdr))
                path = raw / f"synth_{det.name}_{imtype}_{exptime:0.3f}_{seq}.fits"
                fits.HDUList(hdus).writeto(path, overwrite=True)
                written.append(path)
    return written


def build_dataset(out: Path, build: Build, pattern: str = "coords",
                  plan: tuple[tuple[str, float, int], ...] = DEFAULT_PLAN,
                  seed: int = 11) -> dict[str, Any]:
    """
    Write a detector config and its frames under `out`.

    :param out: working directory.
    :param build: the detector build.
    :param pattern: pixel pattern, see `make_frame`.
    :param plan: (image type, exposure time, count) triples.
    :param seed: RNG seed.
    :return: {'config': dict, 'detector': Path to the YAML, 'raw': Path, 'files': list}.
    """
    out.mkdir(parents=True, exist_ok=True)
    detector = out / "detector.yaml"
    detector.write_text(build.to_yaml())
    raw = out / "raw"
    files = write_frames(raw, build, pattern=pattern, plan=plan, seed=seed)
    return {"config": build.to_config(), "detector": detector, "raw": raw, "files": files}


def load_images(build: Build, raw: Path, glob: str = "*.fits"):
    """
    Build DetImages from frames on disk, straight through `ImageCreator`.

    :param build: the detector build, passed to ImageCreator as a dict config.
    :param raw: directory of FITS frames.
    :param glob: which frames to load.
    :return: ImageBundle of the created DetImages.
    """
    from eregion.tasks import ImageCreator

    creator = ImageCreator(detector_config=build.to_config())
    return creator.run(input_source=str(raw / glob), data_on_demand=True).data


ONE_BIAS: tuple[tuple[str, float, int], ...] = (("bias", 0.0, 1),)

"""
Synthetic detector configs, as dicts of the shape `DetectorConfig` accepts.

Each builder returns a `DetectorSpec`, which carries both the config and the geometry the
tests assert against, so a test never has to re-derive a slice the config already states.

Scan slices are in **full DetImage array coordinates**, and their direction matters: when a
prescan's stop sits above its overscan's start, `_between()` in `datamodels/output.py`
returns a step of -1 and the region comes back in readout order. `span()` picks the step the
same way, so a reversed amplifier is written the way a real config writes it
(configs/detectors/deimos_sci.yaml output F).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml

PIXEL_SIZE = 0.015  # mm
SATURATION = 65535


def span(start: int, stop: int) -> slice:
    """
    A slice from start to stop, stepping backwards when start is the higher end. This is
    what `!slice [a, b]` produces through `slice_constructor`, so dict-built and YAML-built
    configs agree.

    :param start: first index, inclusive.
    :param stop: last index, exclusive.
    :return: slice with step 1 or -1.
    """
    return slice(start, stop, -1 if start > stop else 1)


EMPTY = slice(0, 0, 1)  # a declared-but-degenerate scan, as deimos_sci.yaml uses


@dataclass(frozen=True)
class OutputSpec:
    """One readout channel: where its pixels come from, where they land, and its regions."""
    id: str
    ext_id: int | str
    ext_slice: tuple[slice, slice]
    data_slice: tuple[slice, slice]
    serial_prescan: slice = EMPTY
    serial_overscan: slice = EMPTY
    parallel_prescan: slice = EMPTY
    parallel_overscan: slice = EMPTY
    parallel_axis: str = "y"
    readout_pixel: tuple[int, int] = (0, 0)

    def to_config(self) -> dict[str, Any]:
        """:return: the output's entry in a detector config."""
        return {
            "id": self.id,
            "ext_id": self.ext_id,
            "ext_slice": list(self.ext_slice),
            "data_slice": list(self.data_slice),
            "serial_prescan": self.serial_prescan,
            "serial_overscan": self.serial_overscan,
            "parallel_prescan": self.parallel_prescan,
            "parallel_overscan": self.parallel_overscan,
            "parallel_axis": self.parallel_axis,
            "readout_pixel": list(self.readout_pixel),
            "gain": 2.0,
            "read_noise": 5.0,
            "bias_level": 1000,
        }


@dataclass(frozen=True)
class DetectorSpec:
    """One DetImage's worth of config, plus the extension shapes its frames need."""
    name: str
    y_size: int
    x_size: int
    outputs: tuple[OutputSpec, ...]
    ext_shapes: dict[int | str, tuple[int, int]]
    filename_format: str = "*.fits"
    x_cen: float = 0.0
    y_cen: float = 0.0
    angle: float = 0.0
    flip_x: bool = False
    flip_y: bool = False

    def to_config(self) -> dict[str, Any]:
        """:return: the detector's entry under `objects`."""
        return {
            "name": self.name,
            "class": "DetImage",
            "filename_format": self.filename_format,
            "header_index": 0,
            "properties": {
                "x_size": self.x_size,
                "y_size": self.y_size,
                "saturation_level": SATURATION,
                "pixel_size": PIXEL_SIZE,
            },
            "outputs": [o.to_config() for o in self.outputs],
            "focal_plane_position": {
                "x_cen": self.x_cen, "y_cen": self.y_cen, "angle": self.angle,
                "flip_x": self.flip_x, "flip_y": self.flip_y,
            },
        }


@dataclass(frozen=True)
class Build:
    """A whole detector config: one or more detectors sharing one set of FITS files."""
    description: str
    detectors: tuple[DetectorSpec, ...]
    notes: dict[str, Any] = field(default_factory=dict)

    def to_config(self) -> dict[str, Any]:
        """:return: a dict `DetectorConfig` accepts directly, slices included."""
        return {
            "description": self.description,
            "detector_type": "CCD",
            "detector_output_class": "CCDOutput",
            "objects": [d.to_config() for d in self.detectors],
        }

    def to_yaml(self) -> str:
        """:return: the same config as YAML, with slices written as `!slice [start, stop]`."""
        return yaml.dump(self.to_config(), Dumper=_SliceDumper, sort_keys=False, default_flow_style=False)


class _SliceDumper(yaml.SafeDumper):
    """Dumps python slices back out as the `!slice [start, stop]` tag the loader reads."""


def _represent_slice(dumper: yaml.Dumper, value: slice):
    return dumper.represent_sequence("!slice", [value.start, value.stop], flow_style=True)


_SliceDumper.add_representer(slice, _represent_slice)


# --------------------------------------------------------------------------- builders

def two_channel() -> Build:
    """
    The baseline detector: 256 x 320, two channels side by side. chan_1 reads out from the
    bottom left running forwards; chan_2 reads out from the bottom right, so its serial
    slices run backwards and its image region comes back reversed.

    Note chan_2's prescan is `span(319, 299)`, not `span(320, 300)`: 319 is the last valid
    column, and starting one past it silently yields 19 columns instead of 20.

    :return: Build with one detector, two outputs, two FITS extensions.
    """
    y, x, half = 256, 320, 160
    outs = (
        OutputSpec(
            id="chan_1", ext_id=1,
            ext_slice=(span(0, y), span(0, half)), data_slice=(span(0, y), span(0, half)),
            serial_prescan=span(0, 20), serial_overscan=span(140, 160),
            parallel_prescan=EMPTY, parallel_overscan=span(236, 256),
            parallel_axis="y", readout_pixel=(0, 0),
        ),
        OutputSpec(
            id="chan_2", ext_id=2,
            ext_slice=(span(0, y), span(0, half)), data_slice=(span(0, y), span(half, x)),
            serial_prescan=span(319, 299), serial_overscan=span(179, 159),
            parallel_prescan=EMPTY, parallel_overscan=span(236, 256),
            parallel_axis="y", readout_pixel=(0, x - 1),
        ),
    )
    det = DetectorSpec(name="det_1", y_size=y, x_size=x, outputs=outs,
                       ext_shapes={1: (y, half), 2: (y, half)})
    return Build("Synthetic CCD, two channels, chan_2 reversed", (det,))


def parallel_axis_x() -> Build:
    """
    A detector clocked along x: `parallel_axis='x'`, so `serial_axis` is 'y' and the serial
    scans slice rows. No config shipped in configs/detectors/ uses this, so without it the
    'x' branch of serial_axis/parallel_axint/serial_axint is never executed.

    :return: Build with one detector, one output.
    """
    y, x = 256, 160
    out = OutputSpec(
        id="chan_x", ext_id=1,
        ext_slice=(span(0, y), span(0, x)), data_slice=(span(0, y), span(0, x)),
        serial_prescan=span(0, 20), serial_overscan=span(236, 256),
        parallel_prescan=EMPTY, parallel_overscan=span(140, 160),
        parallel_axis="x", readout_pixel=(0, 0),
    )
    det = DetectorSpec(name="det_x", y_size=y, x_size=x, outputs=(out,), ext_shapes={1: (y, x)})
    return Build("Synthetic CCD clocked along x", (det,))


def four_corner() -> Build:
    """
    One detector, four quadrant outputs, each reading out from a different corner, with all
    four scan regions non-degenerate. Covers every combination of serial and parallel
    direction, so a sign error in `_between()` cannot hide behind a symmetric layout.

    :return: Build with one detector, four outputs, four FITS extensions.
    """
    qy, qx = 128, 160
    quads = (
        ("ll", 1, (0, 0), (0, 0), span(0, 20), span(140, 160), span(0, 10), span(118, 128)),
        ("lr", 2, (0, 160), (0, 319), span(319, 299), span(179, 159), span(0, 10), span(118, 128)),
        ("ul", 3, (128, 0), (255, 0), span(0, 20), span(140, 160), span(255, 245), span(137, 127)),
        ("ur", 4, (128, 160), (255, 319), span(319, 299), span(179, 159), span(255, 245), span(137, 127)),
    )
    outs = tuple(
        OutputSpec(
            id=name, ext_id=ext,
            ext_slice=(span(0, qy), span(0, qx)),
            data_slice=(span(y0, y0 + qy), span(x0, x0 + qx)),
            serial_prescan=spre, serial_overscan=sover,
            parallel_prescan=ppre, parallel_overscan=pover,
            parallel_axis="y", readout_pixel=rp,
        )
        for name, ext, (y0, x0), rp, spre, sover, ppre, pover in quads
    )
    det = DetectorSpec(name="det_quad", y_size=256, x_size=320, outputs=outs,
                       ext_shapes={i: (qy, qx) for i in (1, 2, 3, 4)})
    return Build("Synthetic CCD, four quadrant outputs reading out from four corners", (det,))


def decoupled_ext() -> Build:
    """
    An output that reads an interior window of a larger extension and lands at a different
    offset in the DetImage array, so the ext_slice -> data_slice mapping is exercised rather
    than being an identity.

    :return: Build with one detector, one output, one oversized FITS extension.
    """
    ext_shape = (300, 200)
    out = OutputSpec(
        id="window", ext_id=1,
        ext_slice=(span(30, 286), span(25, 185)),   # 256 x 160 out of a 300 x 200 extension
        data_slice=(span(0, 256), span(0, 160)),
        serial_prescan=span(0, 20), serial_overscan=span(140, 160),
        parallel_prescan=span(0, 10), parallel_overscan=span(246, 256),
        parallel_axis="y", readout_pixel=(0, 0),
    )
    det = DetectorSpec(name="det_window", y_size=256, x_size=160, outputs=(out,),
                       ext_shapes={1: ext_shape})
    return Build("Synthetic CCD reading an interior window of a larger extension", (det,))


#: Focal-plane tiles: side in pixels, and the mm centre that lands tile n at pixel offset n.
FP_TILE = 64


def _centre(pixel_offset: int, size: int) -> float:
    """
    The mm centre that makes `construct_focal_plane_image` place a tile at a given pixel
    offset: it computes ``int(cen / pixel_size - size / 2)``.

    :param pixel_offset: wanted x_min or y_min in the mosaic.
    :param size: the tile's size along that axis, in pixels.
    :return: centre in mm.
    """
    return (pixel_offset + size / 2) * PIXEL_SIZE


def focal_plane_tiles(square: bool = True) -> Build:
    """
    Four single-output tiles in a 2x2 mosaic, one placed plainly, one flipped in x, one
    flipped in y and one rotated 90 degrees.

    :param square: square tiles, which rotation preserves. With False the tiles are
        64 x 32, where a 90 degree rotation transposes the array but
        `FocalPlaneImage` still sizes the destination slice from x_size/y_size.
    :return: Build with four detectors, one FITS extension each.
    """
    h = FP_TILE
    w = FP_TILE if square else FP_TILE // 2
    placements = (
        ("fp_plain", 0, 0, 0.0, False, False),
        ("fp_flipx", 0, w, 0.0, True, False),
        ("fp_flipy", h, 0, 0.0, False, True),
        ("fp_rot90", h, w, 90.0, False, False),
    )
    dets = tuple(
        DetectorSpec(
            name=name, y_size=h, x_size=w,
            outputs=(OutputSpec(id="single", ext_id=1,
                                ext_slice=(span(0, h), span(0, w)),
                                data_slice=(span(0, h), span(0, w)),
                                readout_pixel=(0, 0)),),
            ext_shapes={1: (h, w)},
            filename_format=f"*{name}*.fits",
            x_cen=_centre(x0, w), y_cen=_centre(y0, h),
            angle=angle, flip_x=fx, flip_y=fy,
        )
        for name, y0, x0, angle, fx, fy in placements
    )
    return Build(f"Four focal-plane tiles, {'square' if square else 'non-square'}", dets)


#: Every builder, for checks that sweep all of them.
ALL_BUILDERS = {
    "two_channel": two_channel,
    "parallel_axis_x": parallel_axis_x,
    "four_corner": four_corner,
    "decoupled_ext": decoupled_ext,
}

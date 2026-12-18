"""
The PTC task chain and the summaries derived from it, in one place.

The driver, the checker and the invariant tests all need the same chain and the same way of
reading a PTC table, so none of them should carry its own copy.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tests.synthetic.frames import GAIN

#: The scalar columns worth looking at. PTC() emits ~140 per row, several ndarray-valued,
#: so printing the table whole is useless.
SUMMARY_COLUMNS = ["det_id", "output", "exptime", "mean", "std_0-1"]


def ptc_chain(images, trim_start: int = 2) -> dict[str, Any]:
    """
    Run image bundle -> overscan subtraction -> master bias -> masking -> bias subtraction
    -> PTC, exactly as configs/flows/ptc_example.yaml wires it.

    :param images: ImageBundle holding both bias and flat frames.
    :param trim_start: columns of the overscan to skip, passed to ScanSubtraction.
    :return: dict of every intermediate, keyed by step name.
    """
    from eregion.tasks.calibration import MasterBias
    from eregion.tasks.preprocessing import BiasSubtraction, ScanSubtraction, SigmaClipMasking
    from eregion.tasks.ptc import PTC

    scan = ScanSubtraction(which_scan="serial_overscan", method="median_by_axis",
                           trim_start=trim_start)
    raw_biases, raw_flats = images('type == "bias"'), images('type == "flat"')
    biases = scan.run(images=raw_biases).data
    flats = scan.run(images=raw_flats).data
    master = MasterBias(groupby_keys=["det_id"], method="median").run(images=biases)
    masked = SigmaClipMasking().run(images=flats).data
    subtracted = BiasSubtraction(only_image_area=True).run(
        images=masked, master_bias=master.master_bias).data
    ptc = PTC(groupby_keys=["det_id", "exptime"], exptime_key="exptime").run(images=subtracted)
    return {"raw_biases": raw_biases, "raw_flats": raw_flats, "biases": biases, "flats": flats,
            "master": master, "masked": masked, "subtracted": subtracted,
            "ptc": ptc, "table": ptc.ptc_table}


def ptc_summary(table: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce a PTC table to the readable columns and recover the gain.

    Column suffixes are per frame: `_0` and `_1` are the two frames of a flat pair, `_0-1`
    their difference. The shot-noise variance is var(diff)/2, so gain = mean / variance.

    :param table: a PTC result table.
    :return: dataframe with mean, variance and gain_e_per_adu.
    """
    view = table[[c for c in SUMMARY_COLUMNS if c in table]].copy()
    view["variance"] = view["std_0-1"] ** 2 / 2
    view["gain_e_per_adu"] = view["mean"] / view["variance"]
    return view


def recovered_gain(table: pd.DataFrame) -> pd.Series:
    """
    The gain recovered from the brightest exposure, per output.

    Only the brightest point is usable: at low signal the naive estimate sits below the
    truth because read noise also lands in the difference variance.

    :param table: a PTC result table.
    :return: gain per output, in e-/ADU.
    """
    view = ptc_summary(table)
    brightest = view[view["exptime"] == view["exptime"].max()]
    return brightest.set_index("output")["gain_e_per_adu"]


def ptc_linearity(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """
    Fit variance against mean per output. For a shot-noise-limited detector the slope is
    1/gain and the fit is near perfect.

    :param table: a PTC result table.
    :return: {output: {'slope', 'intercept', 'r_squared', 'gain_from_slope'}}.
    """
    out: dict[str, dict[str, float]] = {}
    for name, grp in ptc_summary(table).groupby("output"):
        x, y = grp["mean"].to_numpy(float), grp["variance"].to_numpy(float)
        slope, intercept = np.polyfit(x, y, 1)
        resid = y - (slope * x + intercept)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot else float("nan")
        out[str(name)] = {"slope": float(slope), "intercept": float(intercept),
                          "r_squared": r2, "gain_from_slope": 1.0 / float(slope)}
    return out


def read_noise_from_pair(bias_a, bias_b, output_id: str, region: str = "image",
                         gain: float = GAIN) -> float:
    """
    Read noise from the difference of two bias frames: the difference has sqrt(2) times a
    single frame's noise, and the result is converted to electrons.

    :param bias_a: first overscan-subtracted bias DetImage.
    :param bias_b: second one.
    :param output_id: which output to measure.
    :param region: region to measure over.
    :param gain: e-/ADU.
    :return: read noise in electrons.
    """
    a = bias_a.outputs[output_id].get_var("data", region=region).values
    b = bias_b.outputs[output_id].get_var("data", region=region).values
    return float(np.std(a - b) / np.sqrt(2) * gain)

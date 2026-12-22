#!/usr/bin/env python
"""
eregion driver: build, launch and poke the framework without real detector data.

Agent tooling, not product code. Everything it writes goes under --out (a temp dir by
default), so it never touches the repo.

  python driver.py gendata        synthetic detector YAML + FITS frames
                                  (--pattern noise|coords|regions)
  python driver.py flow           gendata, then run eregion's own ptc_example.yaml
  python driver.py tasks          direct invocation: tasks called in-process on one DetImage
  python driver.py plot           render a PNG from a DetImage and a PTC table
  python driver.py deimos --data D  same flow against real DEIMOS frames in D
  python driver.py all            gendata + flow + tasks + plot

Add -q to silence eregion's per-image INFO logging.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import traceback
from pathlib import Path

# The synthetic detector and its frames live in the repo's test harness, so pytest and this
# driver build byte-identical data from one definition. Only `tests.synthetic` comes from
# the repo: `eregion` still resolves normally, so the driver works against an installed
# wheel from outside the source tree.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.synthetic import (  # noqa: E402
    build as B, detector as D, frames as F, pipeline as P,
)

# ---------------------------------------------------------------- synthetic detector

BIAS_LEVEL = F.BIAS_LEVEL
READ_NOISE = F.READ_NOISE
GAIN = F.GAIN                                                    # e-/ADU
EXPTIMES = sorted({t for _, t, _ in B.DEFAULT_PLAN})
PATTERNS = ("noise", "coords", "regions")

def gendata(out: Path, seed: int = 11, pattern: str = "noise") -> dict:
    """
    Write the synthetic detector config and a bias/flat frame set under out/.

    :param out: Output directory, created if missing.
    :param seed: RNG seed.
    :param pattern: 'noise' for realistic statistics (what the PTC needs), 'coords' for a
        y*1000+x fingerprint per pixel, 'regions' for one constant per region. The last two
        make a slicing mistake visible by eye in the plot and exact in an assertion.
    :return: dict of the paths written.
    :raises ValueError: on an unknown pattern.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern '{pattern}', expected one of {PATTERNS}")
    build = D.two_channel()
    info = B.build_dataset(out, build, pattern=pattern, plan=B.DEFAULT_PLAN, seed=seed)

    flats = [t for kind, t, _ in B.DEFAULT_PLAN if kind == "flat"]
    biases = sum(n for kind, _, n in B.DEFAULT_PLAN if kind == "bias")
    print(f"[gendata] detector config : {info['detector']}")
    print(f"[gendata] pattern         : {pattern}")
    print(f"[gendata] frames          : {len(info['files'])} in {info['raw']}")
    print(f"[gendata]   biases        : {biases}")
    print(f"[gendata]   flats         : {flats}")
    # flow/tasks/plot reuse whatever is already on disk, and the fingerprint patterns carry
    # no noise at all, so a stale 'coords' set would fail the gain check for a reason that
    # has nothing to do with eregion. Leave a note for main() to check.
    (out / "pattern.txt").write_text(pattern)
    return {"detector": info["detector"], "raw": info["raw"], "build": build}


# ---------------------------------------------------------------- ptc summary

# The table reduction and the gain recovery live in tests.synthetic.pipeline
def check_gain(table, expected=GAIN, tol=0.25) -> None:
    """
    Assert the gain recovered from the brightest flats matches the injected one.

    :param table: PTC result dataframe.
    :param expected: Injected gain in e-/ADU.
    :param tol: Allowed absolute deviation.
    """
    got = P.recovered_gain(table)
    assert ((got - expected).abs() < tol).all(), (
        f"recovered gain {list(got)} is not within {tol} of the injected {expected}"
    )
    print(f"[check] gain recovered {list(round(g, 3) for g in got)} e-/ADU "
          f"vs injected {expected} -> OK")


# ---------------------------------------------------------------- flow

def node_result(runner, node: str):
    """
    Look a node's TaskResult up in runner.results, which is keyed 'flow.node'.

    :param runner: A FlowRunner that has run.
    :param node: Bare node name, or the qualified 'flow.node'.
    :return: The node's TaskResult.
    """
    if node in runner.results:
        return runner.results[node]
    hits = [k for k in runner.results if k.split(".")[-1] == node]
    if len(hits) != 1:
        raise KeyError(f"{node!r} matched {hits} in {sorted(runner.results)}")
    return runner.results[hits[0]]


def flow_config() -> Path:
    """
    Locate eregion's own ptc_example.yaml inside the installed package.

    The driver runs the shipped config rather than a copy of it, so an edit that breaks
    the example flow breaks the driver. importlib.resources finds it the same way for an
    editable install and for a wheel.

    :return: Path to configs/flows/ptc_example.yaml.
    """
    from importlib.resources import files

    return Path(str(files("eregion.configs").joinpath("flows/ptc_example.yaml")))


def flow(out: Path, detector: Path, raw: Path, pattern: str = "*.fits",
         bias_pattern: str = "*bias*.fits", identifier: str | None = None,
         fileloader: str | None = None, trim_start: int = 2, trim_end: int = 0,
         check: bool = True, tag: str = "smoke") -> int:
    """
    Run eregion's own ptc_example.yaml end-to-end through FlowRunner.

    :param out: Working directory.
    :param detector: Detector config YAML.
    :param raw: Directory of input FITS frames.
    :param pattern: Glob for every frame.
    :param bias_pattern: Glob for the bias frames.
    :param identifier: Dotted path of an identifier function, or None for the header default.
    :param fileloader: Dotted path of a file loader, or None for the plain FITS default.
    :param trim_start: Scan columns skipped at the start of the overscan before it is measured.
    :param trim_end: Scan columns skipped at the end of the overscan.
    :param check: Assert the recovered gain; only meaningful on synthetic frames.
    :param tag: Name stem for the files written.
    :return: 0 on success.
    """
    from eregion.flow import FlowRunner

    results_dir = out / f"results_{tag}"
    shutil.rmtree(results_dir, ignore_errors=True)  # so a stale file cannot pass for output
    results_dir.mkdir(parents=True, exist_ok=True)

    config = flow_config()
    # Runtime variables reach the task layer with their Python type intact, so the ints stay
    # ints and None stays None. None is what makes ImageCreator keep its header defaults,
    # which is how the synthetic frames are read; `deimos` passes the DEIMOS pair instead.
    runner = FlowRunner(str(config), runtime_variables={
        "DETECTOR_CONFIG": str(detector),
        "BIAS_INPUT_SOURCE": str(raw / bias_pattern),
        "INPUT_SOURCE": str(raw / pattern),
        "OUTPUT_DIR": str(results_dir),
        "IDENTIFIER_FUNC": identifier,
        "FILELOADER_FUNC": fileloader,
        "TRIM_SCAN_START": trim_start,
        "TRIM_SCAN_END": trim_end,
    })
    print(f"[flow] {config}")
    print(f"[flow] {len(runner.flows)} flow(s), order {runner.flow_order}")
    runner.run()
    print("\n[flow] results")
    for node, result in runner.results.items():
        print(f"  {node}: {list(result.keys())}")

    table = node_result(runner, "make_ptc_table")["ptc_table"]
    print(f"\n[flow] ptc_table: {table.shape[0]} rows x {table.shape[1]} cols")
    print(P.ptc_summary(table).to_string(index=False))
    if check:
        check_gain(table)
    produced = sorted(p.relative_to(out).as_posix() for p in results_dir.rglob("*") if p.is_file())
    print(f"\n[flow] wrote {len(produced)} file(s) under {results_dir}:")
    for p in produced:
        print(f"  {p}")
    assert produced, "flow wrote nothing to the output dir"
    (out / f"ptc_table_{tag}.json").write_text(table.to_json(orient="records"))
    return 0


# ---------------------------------------------------------------- direct invocation

def tasks(out: Path, detector: Path, raw: Path) -> int:
    """
    Call the task layer in-process, the layer most changes touch: build DetImages from
    the config, then run preprocessing and analysis tasks directly on them.

    :param out: Working directory.
    :param detector: Detector config YAML.
    :param raw: Directory of input FITS frames.
    :return: 0 on success.
    """
    from eregion.tasks import ImageCreator

    creator = ImageCreator(detector_config=str(detector))
    images = creator.run(input_source=str(raw / "*.fits"), data_on_demand=True).data
    print(f"[tasks] ImageCreator -> {len(images)} DetImage(s)")
    print(images.list[["det_id", "type", "exptime", "filename"]].to_string())

    img = images[0]
    print(f"\n[tasks] DetImage {img.meta.name}: shape {img.shape}, "
          f"dataset vars {list(img.dataset.data_vars)}, outputs {list(img.outputs)}")
    for oid, outp in img.outputs.items():
        full = outp.get_var("data")
        image = outp.get_var("data", region="image")
        over = outp.get_var("data", region="serial_overscan")
        print(f"  {oid}: full{tuple(full.shape)} mean={float(full.mean()):8.2f}  "
              f"image{tuple(image.shape)} mean={float(image.mean()):8.2f}  "
              f"s_overscan{tuple(over.shape)} mean={float(over.mean()):8.2f}")

    # The chain itself is tests.synthetic.pipeline.ptc_chain, the same one
    # test_invariants.py measures, so the driver cannot drift from the suite in which
    # tasks it runs or with what arguments. It returns every intermediate, which is what
    # the printing below reads; only the commentary is the driver's own.
    chain = P.ptc_chain(images)
    print(f"\n[tasks] {len(chain['raw_biases'])} bias, {len(chain['raw_flats'])} flat")

    after = chain["biases"][0].outputs["chan_1"].get_var("data", region="image")
    print(f"[tasks] ScanSubtraction  -> bias chan_1 image mean {float(after.mean()):+.3f} "
          f"(was ~{BIAS_LEVEL:.0f})")

    master = chain["master"]
    mbias = master.master_bias[0]
    print(f"[tasks] MasterBias       -> {len(master.master_bias)} frame(s), "
          f"chan_1 image mean {float(mbias.outputs['chan_1'].get_var('data', region='image').mean()):+.3f}")

    brightest = max(EXPTIMES)
    for im in chain["subtracted"]:
        if im.image_type["exptime"] == brightest:
            sig = im.outputs["chan_1"].get_var("data", region="image")
            print(f"[tasks] BiasSubtraction  -> {brightest}s flat chan_1 signal mean "
                  f"{float(sig.mean()):.1f} ADU (expect ~{F.FLUX * brightest / GAIN:.0f})")
            break

    table = chain["table"]
    print(f"\n[tasks] PTC -> {table.shape[0]} rows x {table.shape[1]} cols")
    print(P.ptc_summary(table).to_string(index=False))
    check_gain(table)
    table.to_json(out / "ptc_table_direct.json", orient="records")
    return 0


# ---------------------------------------------------------------- plot

def plot(out: Path, detector: Path, raw: Path) -> int:
    """
    Render a PNG: the two channels of one frame with their scan regions shaded, plus a
    mean-vs-variance PTC curve. This is the viewable artifact for a headless run.

    :param out: Working directory.
    :param detector: Detector config YAML.
    :param raw: Directory of input FITS frames.
    :return: 0 on success.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from eregion.tasks import ImageCreator

    creator = ImageCreator(detector_config=str(detector))
    images = creator.run(input_source=str(raw / f"*flat_{max(EXPTIMES):0.3f}*.fits"),
                         data_on_demand=True).data
    img = images[0]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), tight_layout=True)
    for ax, (oid, outp) in zip(axes, img.outputs.items()):
        outp.show(ax=ax, shade_regions=True)
        ax.set_title(f"{img.meta.name} / {oid}")

    ax = axes[2]
    table_path = next((p for p in (out / "ptc_table_smoke.json", out / "ptc_table_direct.json")
                       if p.exists()), None)
    if table_path is None:
        ax.text(0.5, 0.5, "run `flow` or `tasks` first\nfor the PTC panel", ha="center")
    else:
        view = P.ptc_summary(pd.DataFrame(json.loads(table_path.read_text())))
        for outid, grp in view.groupby("output"):
            grp = grp.sort_values("mean")
            ax.plot(grp["mean"], grp["variance"], "o-", label=str(outid))
        ax.plot(view["mean"], view["mean"] / GAIN, "k--", label=f"shot noise, gain={GAIN}")
        ax.set_xlabel("signal mean [ADU]")
        ax.set_ylabel("variance of the pair difference / 2 [ADU^2]")
        ax.set_title(f"PTC ({table_path.name})")
        ax.legend()
        ax.grid(True)

    png = out / "eregion_smoke.png"
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(f"[plot] wrote {png} ({png.stat().st_size} bytes)")
    return 0


# ---------------------------------------------------------------- deimos data

def deimos(out: Path, data: Path, detector: Path) -> int:
    """
    Run the same flow against real DEIMOS frames, with the DEIMOS identifier and loader.

    :param out: Working directory.
    :param data: Directory of DEIMOS FITS frames.
    :param detector: Detector config YAML to use.
    :return: 0 on success.
    """
    return flow(out, detector, data, pattern="*.fits", bias_pattern="*bias*.fits",
                identifier="eregion.tasks.custom.guess_image_type_from_filename_DEIMOS",
                fileloader="eregion.tasks.custom.load_image_fits_DEIMOS",
                trim_start=6, check=False, tag="deimos")


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["gendata", "flow", "tasks", "plot", "deimos", "all"])
    p.add_argument("--out", default=os.environ.get("EREGION_DRIVER_OUT", "/tmp/eregion-driver"),
                   help="working directory for generated data and results")
    p.add_argument("--data", help="real FITS directory, for `deimos`")
    p.add_argument("--detector", help="detector config YAML, for `deimos`")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--pattern", choices=PATTERNS, default="noise",
                   help="pixel values for `gendata`: noise for statistics, coords for a "
                        "y*1000+x fingerprint, regions for one constant per region")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="silence eregion's INFO logging, which is per-image and very noisy")
    args = p.parse_args(argv)

    if args.quiet:
        # configure_logger() pins each named logger to INFO with its own handler and
        # propagate=False, so raising a root level does nothing; disable() is the cutoff
        # that applies at emit time regardless.
        logging.disable(logging.INFO)

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"[driver] out = {out}")

    if args.command == "deimos":
        if not args.data or not args.detector:
            p.error("deimos needs --data and --detector")
        return deimos(out, Path(args.data).resolve(), Path(args.detector).resolve())

    if args.pattern != "noise" and args.command != "gendata":
        p.error(f"--pattern {args.pattern} only applies to gendata; the pipeline commands "
                f"need the noise pattern to produce meaningful statistics")

    detector, raw = out / "detector.yaml", out / "raw"
    marker = out / "pattern.txt"
    if args.command == "gendata" or not detector.exists() or not any(raw.glob("*.fits")):
        paths = gendata(out, args.seed, args.pattern)
        detector, raw = paths["detector"], paths["raw"]
        if args.command == "gendata":
            return 0
    elif marker.exists() and marker.read_text().strip() != "noise":
        p.error(f"{out} holds '{marker.read_text().strip()}' frames, which carry no noise; "
                f"run `gendata` (or pass a different --out) before {args.command}")

    if args.command in ("flow", "all"):
        flow(out, detector, raw)
    if args.command in ("tasks", "all"):
        tasks(out, detector, raw)
    if args.command in ("plot", "all"):
        plot(out, detector, raw)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)

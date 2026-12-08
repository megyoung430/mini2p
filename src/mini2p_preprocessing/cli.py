"""Command-line entry points.

``mini2p-preprocess --config ... --input ... --output-dir ...`` runs phase correction,
distortion correction and registration; ``mini2p-extract --config ... --plane-dir ...
--seg ...`` extracts fluorescence from Cellpose masks into a Suite2p plane folder, and
``mini2p-extract-batch --config ...`` does so for every run of the config's batch that has
its masks;
``mini2p-movie --config ...`` writes the movies of a run's preprocessing stages set in the
config's ``[movies]`` section (any setting can be overridden, e.g. ``--session 224``);
``mini2p-natex --config ... --plane-dir ...`` runs NATEX's calcium processing on a plane;
``mini2p-compare-registrations <aligned folder>`` compares the registrations of a sweep.
"""

from __future__ import annotations

import argparse
import logging
import os
import types
import typing
from pathlib import Path

from .cell_snr import N_CELLS, SCAN_PX
from .config import load_settings, with_destriping
from .extraction import run_cellpose_extraction
from .movies import MovieSettings, load_movie_settings, make_movies
from .natex import load_natex_settings, run_natex
from .pipeline import run_pipeline
from .raw_previews import plan_previews, run_previews
from .registration_comparison import (
    BLOCK_FRAMES,
    CELL_MINUTES,
    DETREND_S,
    N_BLOCKS,
    N_FRAMES,
    PATCH_PX,
    TABLE_NAME,
    output_stems,
    prepare_comparison,
    run_comparison,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="pipeline TOML file")
    parser.add_argument("--input", type=Path, required=True, help="raw interleaved TIFF")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="final output folder, e.g. RUN_DIR/with_distortion_correction/without_destriping "
        "(RUN_DIR/without_distortion_correction/... when [distortion] mode is off)",
    )
    parser.add_argument(
        "--destripe", choices=["0", "1"], help="override destripe.enabled from the config"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    settings = load_settings(args.config)
    if args.destripe is not None:
        settings = with_destriping(settings, args.destripe == "1")
    run_pipeline(args.input, args.output_dir, settings)


def extract_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract traces from Cellpose masks")
    parser.add_argument("--config", type=Path, required=True, help="pipeline TOML file")
    parser.add_argument("--plane-dir", type=Path, required=True, help="suite2p/plane0 folder")
    parser.add_argument("--seg", type=Path, required=True, help="Cellpose *_seg.npy file")
    parser.add_argument(
        "--mask-image",
        type=Path,
        help="image the masks were drawn on, if from another registration",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    run_cellpose_extraction(args.seg, args.plane_dir, load_settings(args.config), args.mask_image)


# Every [movies] setting, with its command-line help; choices come from the settings model.
MOVIE_HELP = {
    "cohort": "cohort folder, e.g. cohort-01",
    "subject": "subject folder or part of it, e.g. sub-03 or MY_71_R",
    "session": "session number, e.g. 224",
    "run": "run number, e.g. 1 for run-01",
    "run_dir": "a run folder by path (laid out like run-XX/), instead of cohort ... run",
    "variant": "variant folder, e.g. with_distortion_correction/with_destriping",
    "alignment": "registration to use: auto (the one aligned_* folder), structural or functional",
    "whole_recording": "every frame (--no-whole-recording: start to end frame)",
    "start_frame": "first frame (0-based); implies --no-whole-recording",
    "end_frame": "last frame, included; implies --no-whole-recording",
    "stage_raw": "movie of the acquired TIFF",
    "stage_bidiphase": "movie after phase correction (and destriping)",
    "stage_undistorted": "movie after distortion correction",
    "stage_registered": "movie after motion registration",
    "stage_background_removed": "registered movie with the background regressed out",
    "background_source": "background of that movie: vessel or non_roi (outside the ROIs)",
    "unaveraged_movie": "every frame",
    "averaged_movie": "average_frames frames per movie frame",
    "behavior": "also each movie with the behavior video on the left, in sync",
    "derivatives_root": "folder holding cohort-XX/<subject>/ses-*/funcimg/run-XX",
    "raw_tiff": "the acquired TIFF, if not where source_tiff.json says",
    "behavior_video": "the behavior video, if not where video_frame_times.npz says",
    "output_dir": (
        "where to write (default: run-XX/<variant>/aligned_<channel>/<save_folder>/movies)"
    ),
    "overwrite": "replace existing movies",
    "save_folder": "Suite2p output folder inside the aligned_<channel> folder",
    "channel": "both side by side (functional left), or one alone",
    "average_frames": "frames per averaged movie frame (2-256)",
    "average_mode": "bin (non-overlapping) or rolling (running mean)",
    "speed": "playback speed, x real time (a movie must play at >= 1 fps)",
    "black_percentile": "percentile shown black",
    "white_percentile": "percentile shown white",
    "gamma": "display gamma",
    "spatial_sigma_px": "Gaussian smoothing of averaged frames (px)",
    "upscale": "pixels drawn upscale x upscale",
    "label": "stage, time, frames, speed and channel burnt in",
    "suite2p_crop": "also a copy of each registered movie cropped to where shifts never wrap",
    "contrast_sample_frames": "frames sampled for the display range",
    "quality": "H.264 quality, 0-10",
}


def _movie_option(name: str) -> dict:
    """argparse keywords for one MovieSettings field, from its type."""
    kind = MovieSettings.model_fields[name].annotation
    if typing.get_origin(kind) in (typing.Union, types.UnionType):  # X | None
        kind = next(a for a in typing.get_args(kind) if a is not type(None))
    if kind is bool:
        return {"action": argparse.BooleanOptionalAction}
    if typing.get_origin(kind) is typing.Literal:
        return {"choices": list(typing.get_args(kind))}
    return {"type": _named_path if kind is Path else kind}


def _named_path(text: str) -> Path:
    """A folder or file on the command line; empty (an unset shell variable) is refused."""
    if not text.strip():
        raise argparse.ArgumentTypeError("a path must be given, not left empty")
    return Path(text)


def movie_main(argv: list[str] | None = None) -> None:
    """Movies of a run's preprocessing stages, as set in [movies]; options override it."""
    parser = argparse.ArgumentParser(
        description="Movies of a run's preprocessing stages. Everything is set in the [movies] "
        "section of the config; each option below overrides one of its settings."
    )
    parser.add_argument("--config", type=Path, required=True, help="pipeline TOML file")
    for name, text in MOVIE_HELP.items():
        parser.add_argument(f"--{name.replace('_', '-')}", help=text, **_movie_option(name))
    args = parser.parse_args(argv)
    chosen = {k: getattr(args, k) for k in MOVIE_HELP if getattr(args, k) is not None}
    by_name = {"cohort", "subject", "session", "run", "derivatives_root"} & set(chosen)
    if by_name and "run_dir" in chosen:
        parser.error("Give --run-dir or the run by name (--cohort ... --run), not both")
    if by_name:  # the command line chooses the run by name: a run_dir in the config yields
        chosen["run_dir"] = None
    if {"start_frame", "end_frame"} & set(chosen):
        if chosen.get("whole_recording"):
            parser.error("--whole-recording and --start-frame/--end-frame contradict each other")
        chosen["whole_recording"] = False
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:
        settings = load_movie_settings(args.config, **chosen)
        # Only a run given by path without its own settings record needs the config's.
        written = make_movies(settings, lambda: load_settings(args.config))
    except (ValueError, FileNotFoundError, FileExistsError) as error:  # incl. ValidationError
        parser.error(str(error))
    for path in written:
        print(path)


def natex_main(argv: list[str] | None = None) -> None:
    """NATEX (MINI2P toolbox) on Suite2p plane folders: ΔF/F, transients, SNR, events."""
    parser = argparse.ArgumentParser(
        description="NATEX's calcium processing on a plane: ΔF/F, significant transients, SNR "
        "and cleaned events per ROI, saved with a QC PDF in <plane>/natex (settings: [natex])"
    )
    parser.add_argument("--config", type=Path, required=True, help="pipeline TOML file")
    parser.add_argument(
        "--plane-dir", type=Path, required=True, nargs="+", help="suite2p/plane0 folder(s)"
    )
    parser.add_argument("--output-dir", type=Path, help="instead of <plane>/natex (one plane)")
    parser.add_argument("--overwrite", action="store_true", help="replace earlier results")
    args = parser.parse_args(argv)
    if args.output_dir and len(args.plane_dir) > 1:
        parser.error("--output-dir takes one plane folder")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:
        settings = load_natex_settings(args.config)
        coefficient = load_settings(args.config).fluorescence.neuropil_coefficient
        for plane_dir in args.plane_dir:
            print(run_natex(plane_dir, settings, coefficient, args.output_dir, args.overwrite))
    except (ValueError, FileNotFoundError, FileExistsError) as error:  # incl. ValidationError
        parser.error(str(error))


def raw_means_main(argv: list[str] | None = None) -> None:
    """Raw mean images of the first frames of every raw TIFF of one or more subjects."""
    parser = argparse.ArgumentParser(
        description="Mean image of the first frames of each channel of every "
        "<subject>/ses-*/funcimg/*.tif, before any preprocessing, saved in "
        "<derivatives subject>/<session>/funcimg/preview-all-tifs/ with one overview PDF per "
        "subject; TIFFs already previewed there are not read again"
    )
    parser.add_argument("--config", type=Path, required=True, help="pipeline TOML ([channels])")
    parser.add_argument(
        "--subject-dir", type=_named_path, required=True, nargs="+", help="raw subject folder(s)"
    )
    parser.add_argument(
        "--derivatives-subject-dir", type=_named_path, nargs="+",
        help="derivatives folder of each subject (default: 'rawdata' replaced by 'derivatives')",
    )  # fmt: skip
    parser.add_argument("--frames", type=int, default=500, help="first frames to average")
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error(f"--frames must be at least 1, got {args.frames}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:  # only the request is checked here; errors during the run raise as they are
        channels = load_settings(args.config).channels
        plan = plan_previews(
            args.subject_dir, args.derivatives_subject_dir, args.frames,
            channels.n_channels, channels.names,
        )  # fmt: skip
    except (ValueError, FileNotFoundError) as error:  # incl. ValidationError
        parser.error(str(error))
    rows = run_previews(plan, args.frames, channels.n_channels, channels.names)
    failed = [row for row in rows if row["status"] == "failed"]
    counts = {s: sum(r["status"] == s for r in rows) for s in ("written", "exists")}
    print(f"{len(rows) - len(failed)} of {len(rows)} TIFFs previewed "
          f"({counts['written']} new, {counts['exists']} already there)")  # fmt: skip
    for row in failed:
        print(f"FAILED {row['tiff']}: {row['error']}")
    if failed:
        raise SystemExit(1)


def compare_registrations_main(argv: list[str] | None = None) -> None:
    """Alignment and signal quality of every registration of one recording, side by side."""
    parser = argparse.ArgumentParser(
        description="Measure every <save_folder>/plane0 in an aligned_<channel> folder the "
        "same way (alignment, signal quality, and SNR and transients of Cellpose masks or of "
        "putative cells) and save a table and figures in "
        f"<aligned folder>/registration_comparison/{TABLE_NAME}.*"
    )
    parser.add_argument("aligned_folder", type=Path, help="aligned_<channel> folder")
    parser.add_argument("--frames", type=int, default=N_FRAMES,
                        help="evenly spaced frames for the alignment measures")  # fmt: skip
    parser.add_argument("--blocks", type=int, default=N_BLOCKS,
                        help="contiguous blocks for the signal measures")  # fmt: skip
    parser.add_argument("--block-frames", type=int, default=BLOCK_FRAMES,
                        help="frames per block (shorter if the blocks do not fit)")  # fmt: skip
    parser.add_argument("--patch-px", type=int, default=PATCH_PX,
                        help="side of the pixel patches the signal measures use")  # fmt: skip
    parser.add_argument("--detrend-s", type=float, default=DETREND_S,
                        help="high-pass window of the signal measures (s)")  # fmt: skip
    parser.add_argument("--cell-minutes", type=float, default=CELL_MINUTES,
                        help="first minutes for the cells' SNR and transients "
                        "(0: the whole recording)")  # fmt: skip
    parser.add_argument("--scan-px", type=int, default=SCAN_PX,
                        help="scan width in px (sets the cells' disc and ring sizes)")  # fmt: skip
    parser.add_argument(
        "--cells", type=int, default=N_CELLS, help="putative cells per registration"
    )
    parser.add_argument("--seg", type=Path, help="Cellpose *_seg.npy whose masks are the cells "
                        "(default: the one in the nearest cell_segmentation/ folder at or above "
                        "the aligned folder, within its run-XX folder)")  # fmt: skip
    parser.add_argument("--mask-image", type=Path, help="image the masks were drawn on "
                        "(default: the PNG or TIFF named like the _seg.npy)")  # fmt: skip
    parser.add_argument("--putative-cells", action="store_true",
                        help="use putative cells even when a segmentation is found")  # fmt: skip
    parser.add_argument("--config", type=Path, help="pipeline TOML whose [fluorescence] mask "
                        "limits and cell diameter align the masks (default: defaults)")  # fmt: skip
    parser.add_argument("--overwrite", action="store_true", help="replace an earlier comparison")
    args = parser.parse_args(argv)
    if args.cell_minutes < 0:
        parser.error("--cell-minutes must be 0 (whole recording) or positive")
    for name in ("frames", "blocks", "block_frames", "patch_px", "scan_px", "cells"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.detrend_s <= 0:
        parser.error("--detrend-s must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:  # only the request is checked here; errors while measuring raise as they are
        settings = load_settings(args.config) if args.config else None
        planes, plan = prepare_comparison(
            args.aligned_folder, args.frames, args.blocks, args.block_frames, args.overwrite,
            args.cell_minutes or None, args.scan_px, args.cells, args.seg, args.mask_image,
            args.putative_cells, settings.fluorescence if settings else None,
            settings.registration.diameter_px if settings else None,
        )  # fmt: skip
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    rows = run_comparison(args.aligned_folder, planes, plan, args.patch_px, args.detrend_s)
    print(f"Cells: {rows[0]['n_cells']} {rows[0]['cells']}")
    print_summary(rows)
    print(f"Saved {output_stems(args.aligned_folder)[0].parent}")


SUMMARY_COLUMNS = [
    "registration", "n_cells", "red_corr_median", "red_residual_shift_px", "red_fluctuation_pct",
    "green_local_corr_contrast", "green_noise_level", "green_cell_resting_snr_median",
    "green_cell_transients_per_min", "green_cell_transients_flipped_per_min",
    "red_cell_transients_per_min",
]  # fmt: skip


def print_summary(rows: list[dict]) -> None:
    """The main measures, one registration per line."""
    first = max(len(row["registration"]) for row in rows + [{"registration": "registration"}])
    widths = [max(len(column), 10) for column in SUMMARY_COLUMNS[1:]]
    header = [f"{'registration':<{first}}"]
    print(
        "  ".join(header + [f"{c:>{w}}" for c, w in zip(SUMMARY_COLUMNS[1:], widths, strict=True)])
    )
    for row in rows:
        values = [f"{row[c]:>{w}.4g}" for c, w in zip(SUMMARY_COLUMNS[1:], widths, strict=True)]
        print("  ".join([f"{row['registration']:<{first}}"] + values))


BATCH_ARRAY_SCRIPT = "scripts/slurm/batch_array.sh"


def batch_main(argv: list[str] | None = None) -> None:
    """Plan the batch, or prepare and run it as a SLURM array (one job per TIFF)."""
    parser = argparse.ArgumentParser(
        description="The [batch] of a pipeline TOML: 'plan' shows what it would do, 'prepare' "
        "freezes the config and writes the task list of a SLURM array, and 'task' runs one "
        f"row of that list (what each job of {BATCH_ARRAY_SCRIPT} does)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--config", type=Path, required=True, help="pipeline TOML with [batch]")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", type=Path, required=True, help="pipeline TOML with [batch]")
    prepare.add_argument(
        "--allow-queued", action="store_true",
        help="prepare even though batch array jobs are still queued or running",
    )  # fmt: skip
    task = commands.add_parser("task")
    task.add_argument("--tasks", type=Path, required=True, help="batch_tasks_<time>.json")
    task.add_argument(
        "--index", type=int, default=None,
        help="row to run, from 1 (default: $SLURM_ARRAY_TASK_ID)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    handlers = {"plan": _batch_plan, "prepare": _batch_prepare, "task": _batch_task}
    handlers[args.command](args, parser)


def _batch_plan(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """``mini2p-batch plan``: print what the batch would do with each TIFF."""
    from .batch import format_plan, load_batch_settings, plan_batch
    from .config import distortion_corrected

    try:  # only the request is checked here
        batch = load_batch_settings(args.config)
        plan = plan_batch(batch, corrected=distortion_corrected(load_settings(args.config)))
    except (ValueError, FileNotFoundError) as error:  # incl. ValidationError
        parser.error(str(error))
    print(format_plan(plan))


def _batch_prepare(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """``mini2p-batch prepare``: write the task list, list the skips, print the sbatch line."""
    import sys
    from collections import Counter

    from .batch import prepare_array

    try:  # only the request is checked here
        tasks, launch = prepare_array(args.config, allow_queued=args.allow_queued)
    except (ValueError, FileNotFoundError, RuntimeError) as error:  # incl. ValidationError
        parser.error(str(error))
    skipped = Counter(p.reason for p in launch.plan if p.action == "skip")
    for reason, count in sorted(skipped.items()):
        print(f"skip {count:>4}: {reason}")
    if tasks is None:
        print("Nothing to run.")
        return
    n_tasks = len(launch.pending)
    print(f"{n_tasks} runs to do; task list {tasks}")
    print(
        "Submit this task list (the newest one, if you prepare again) from the repo folder:\n"
        f"  mkdir -p slurm_logs && MINI2P_ENV={sys.prefix} sbatch --array=1-{n_tasks} "
        f'--comment="{tasks.parent}" {BATCH_ARRAY_SCRIPT} {tasks}'
    )
    print(
        "(the --comment ties the jobs to this mouse's derivatives folder, so the next "
        "prepare for it waits for them)"
    )


def _batch_task(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """``mini2p-batch task``: run one row of a task list (the array's index by default)."""
    from .batch import run_array_task

    index = args.index
    if index is None:
        if "SLURM_ARRAY_TASK_ID" not in os.environ:
            parser.error("give --index, or run inside a SLURM array job")
        index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    print(f"Task {index}: {run_array_task(args.tasks, index)}")


def export_means_main(argv: list[str] | None = None) -> None:
    """Export every run's mean images (and cropped ones) and a review PDF, from [exports]."""
    from .exports import (
        export_all_mean_images,
        find_run_planes,
        load_export_settings,
        require_run_count,
        write_comparison_pdf,
        write_high_resolution_pdf,
    )

    parser = argparse.ArgumentParser(
        description="For every run of [exports] run_subdir in the session range: the green and "
        "red mean images (raw TIFFs, fixed-contrast PNGs, overlay) and the same cropped to the "
        "region no frame's shifts wrap into, beside each ops.npy; then one PDF with green and "
        "red side by side, a page per run, in the subject folder (as the batch notebook's "
        "export cells)"
    )
    parser.add_argument("--config", type=Path, required=True, help="pipeline TOML with [exports]")
    parser.add_argument(
        "--pdf", default=None, help="PDF file name (default: meanImg_contrast_<sessions>.pdf)"
    )
    parser.add_argument("--high-resolution", action="store_true",
                        help="also the PDF with green and red on separate full pages")  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:  # only the request is checked here
        exports = load_export_settings(args.config)
        runs = find_run_planes(exports.subject_dir, exports.session_first, exports.session_last,
                               exports.run_subdir, exports.alignment)  # fmt: skip
        require_run_count(runs, exports.expected_runs)
        label = exports.session_label
        pdf_name = args.pdf or f"meanImg_contrast_{label}.pdf"
        if Path(pdf_name).name != pdf_name or not pdf_name.endswith(".pdf"):
            raise ValueError(f"--pdf must be a file name ending in .pdf, not {pdf_name!r}")
        pdf = exports.subject_dir / pdf_name
        if pdf.exists() and not exports.pdf_overwrite:
            raise FileExistsError(f"{pdf} exists; set [exports] pdf_overwrite = true to replace")
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{len(runs)} runs in run-XX/{exports.run_subdir}/")
    summary = export_all_mean_images(
        runs, exports.subject_dir, label, exports.contrast, exports.overwrite
    )
    print("Summary:", summary)
    print("Saved:", write_comparison_pdf(runs, pdf, exports.contrast,
                                         f"Mini2P registered mean images, {label}",
                                         overwrite=exports.pdf_overwrite))  # fmt: skip
    if args.high_resolution:
        high_res = (
            exports.subject_dir / f"meanImg_high_resolution_{2 * len(runs)}_pages_{label}.pdf"
        )
        print("Saved:", write_high_resolution_pdf(
            runs, high_res, exports.contrast, f"Mini2P high-resolution mean images, {label}",
            dpi=exports.high_resolution_dpi, overwrite=exports.pdf_overwrite))  # fmt: skip


def extract_batch_main(argv: list[str] | None = None) -> None:
    """Extract every run of [exports] run_subdir from its [batch] cellpose_seg masks."""
    from .cellpose_batch import (
        check_masks,
        extract_request,
        format_report,
        load_request,
        runs_not_extracted,
        write_request_review_pdf,
        write_request_summary,
    )

    parser = argparse.ArgumentParser(
        description="For every registered run of [exports] run_subdir in the session range "
        "that has its Cellpose masks (run-XX/<[batch] cellpose_seg>, drawn on "
        "<cellpose_image>; either may list alternatives, such as masks drawn on the whole or "
        "the cropped mean image): align the masks onto the run's mean image and extract stat, F, "
        "Fneu, iscell, spks and the red traces into its suite2p/plane0 (as the batch "
        "notebook's extraction cell); then a summary and a mask-alignment PDF in the subject "
        "folder. Runs extracted before from the same masks and settings are kept. Exits with "
        "an error if no run has masks (before writing anything), or if any run with masks "
        "got no traces (failed, unfinished batch run, or kept extraction from other masks)."
    )
    parser.add_argument("--config", type=Path, required=True,
                        help="pipeline TOML with [exports] and [batch]")  # fmt: skip
    parser.add_argument("--dry-run", action="store_true",
                        help="check the config and list which runs have masks; extract "
                        "nothing")  # fmt: skip
    parser.add_argument("--overwrite", action="store_true",
                        help="replace earlier extractions too, including ones from other "
                        "masks (default: keep them)")  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    try:  # the config, its settings and the run count are checked before anything else
        request = load_request(args.config)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    checks = check_masks(request, args.overwrite)
    with_masks = [c for c in checks if c.seg_found]
    print(f"{len(with_masks)} of {len(checks)} runs have masks")
    if args.dry_run:
        for c in checks:
            print(f"  ses-{c.session} {c.run}: {c.state} {c.seg_file}")
        return
    if not with_masks:
        tried = " or ".join(f"run-XX/{seg}" for seg in request.batch.cellpose_seg)
        parser.error(f"no run of {request.exports.run_subdir} has masks at {tried}; check "
                     "[batch] cellpose_seg")  # fmt: skip
    rows = extract_request(request, args.overwrite)
    print(format_report(rows))
    summary = write_request_summary(rows, request)
    print("Saved:", summary)
    print("Saved:", write_request_review_pdf(rows, request))
    not_extracted = runs_not_extracted(rows, checks)
    if not_extracted:
        raise SystemExit(f"{len(not_extracted)} run(s) with masks got no traces; see {summary}")


if __name__ == "__main__":
    main()

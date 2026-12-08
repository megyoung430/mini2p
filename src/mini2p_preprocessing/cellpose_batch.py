"""Cellpose extraction for every batch run, with a summary and a mask-alignment review PDF.

The masks for ``run-XX`` are drawn on the registration in ``run-XX/suite2p`` (e.g. the
first frames of the recording); each variant subfolder, ``run-XX/<variant>``, has its
own full registration. The masks are aligned onto each variant before extraction.
"""

from __future__ import annotations

import contextlib
import json
import logging
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .alignment import load_reference_image
from .batch import BatchSettings, batch_settings_from_toml, read_existing_run
from .config import (
    VARIANTS,
    MotionSource,
    PipelineSettings,
    run_dir_of,
    settings_from_toml,
    variant_dir_of,
)
from .contrast import scale_contrast
from .exports import (
    Contrast,
    ExportSettings,
    RunPlane,
    export_settings_from_toml,
    find_run_planes,
    require_run_count,
)
from .extraction import (
    EXTRACTION_RECORD,
    ExtractionRefused,
    crop_record_key,
    file_sha256,
    load_cellpose_labels,
    masks_in_full_frame,
    run_cellpose_extraction,
)
from .plane import load_plane_traces
from .plots import plot_mask_alignment, plot_masks_on
from .progress import PROGRESS_EVERY_S, ProgressLog

log = logging.getLogger(__name__)

ALIGNMENT_FIELDS = (
    "dy",
    "dx",
    "rank_correlation_before",
    "rank_correlation_after",
    "quadrants_used",
    "dropped_labels",
)
# Statuses that need a look: no traces were written from these masks.
ATTENTION = ("failed", "no masks", "incomplete run", "other extraction")
# Of those, the ones a batch command fails on: masks were there but gave no traces.
# "no masks" is not one: segmenting is done by hand and some runs may not be done yet.
NOT_EXTRACTED = ("failed", "incomplete run", "other extraction")


# ---- analysis: decisions on one run (pure) ---------------------------------------


def summary_row(session: int, run: str, variant: str, plane_dir: Path, **fields) -> dict:
    row = {"session": session, "run": run, "variant": variant, "plane_dir": str(plane_dir)}
    row.update({"status": None, "error": None, "n_rois": None, "seg_file": None})
    row.update({"mask_image": None, "source_check": None, **dict.fromkeys(ALIGNMENT_FIELDS)})
    return {**row, **fields}


def row_from_record(row: dict, record: dict, status: str) -> dict:
    alignment = record.get("mask_alignment") or {}
    found = {key: alignment.get(key) for key in ALIGNMENT_FIELDS}
    return {**row, **found, "status": status, "n_rois": record.get("n_rois")}


def extraction_key(seg_file: Path, mask_image: Path, settings: PipelineSettings) -> dict:
    """What an extraction depends on, as stored in its record."""
    return {
        "seg_file": str(Path(seg_file).resolve()),
        "seg_sha256": file_sha256(seg_file),
        "mask_image": str(Path(mask_image).resolve()),
        "mask_image_sha256": file_sha256(mask_image),
        **crop_record_key(mask_image),
        "fluorescence_settings": json.loads(settings.fluorescence.model_dump_json()),
        "diameter_px": settings.registration.diameter_px,
    }


def compare_record(record: dict | None, key: dict) -> str:
    """'none', 'current' (same inputs and settings), 'stale' (same files since
    changed, or other settings) or 'other' (different masks or no alignment)."""
    if record is None:
        return "none"
    if all(record.get(name) == value for name, value in key.items()):
        return "current"
    same_files = (record.get("seg_file"), record.get("mask_image")) == (
        key["seg_file"],
        key["mask_image"],
    )
    return "stale" if same_files else "other"


def source_mismatch(plane_source: Path | None, mask_source: Path | None) -> str | None:
    if plane_source is None or mask_source is None or plane_source == mask_source:
        return None
    return (
        f"The masks' registration is of {mask_source.name} but this plane is of "
        f"{plane_source.name}; check the run numbering"
    )


# ---- I/O: one run, all runs --------------------------------------------------------


def unfinished_batch_status(variant_dir: Path) -> str | None:
    """The batch status of a variant whose manifest says it is not complete (e.g.
    ``running``, ``interrupted``), else None."""
    plane_run = read_existing_run(variant_dir)
    if plane_run is None or plane_run.evidence != "manifest":
        return None
    status = plane_run.metadata.get("status")
    return None if status in (None, "complete") else status


def _read_record(plane_dir: Path) -> dict | None:
    path = Path(plane_dir) / EXTRACTION_RECORD
    return json.loads(path.read_text()) if path.is_file() else None


def extract_run(
    plane_dir: Path,
    run_dir: Path,
    seg_file: Path,
    mask_image: Path,
    settings: PipelineSettings,
    overwrite: bool,
    row: dict,
) -> dict:
    """Align and extract one variant plane. Refusals are reported in the row; anything
    else (a bug, out of memory) is raised."""
    row = {**row, "seg_file": str(seg_file), "mask_image": str(mask_image)}
    plane_run = read_existing_run(variant_dir_of(plane_dir))
    unfinished = unfinished_batch_status(variant_dir_of(plane_dir))
    if unfinished is not None:
        return {**row, "status": "incomplete run", "error": f"batch status {unfinished}"}
    if not seg_file.is_file():
        return {**row, "status": "no masks"}
    if not mask_image.is_file():
        return {**row, "status": "failed", "error": f"Mask image not found: {mask_image}"}
    mask_run = read_existing_run(run_dir)
    plane_source = plane_run.source if plane_run else None
    mismatch = source_mismatch(plane_source, mask_run.source if mask_run else None)
    if mismatch:
        return {**row, "status": "failed", "error": mismatch}
    row["source_check"] = "same TIFF" if plane_run and mask_run else "unverified"

    record = _read_record(plane_dir)
    state = compare_record(record, extraction_key(seg_file, mask_image, settings))
    if state == "current" and not overwrite:
        return row_from_record(row, record, "existing")
    if state == "other" and not overwrite:
        return {
            **row,
            "status": "other extraction",
            "error": f"kept the extraction from {record.get('seg_file')}; overwrite to replace",
        }
    try:
        run_cellpose_extraction(seg_file, plane_dir, settings, mask_image=mask_image)
    except ExtractionRefused as refusal:
        log.error("Extraction refused for %s: %s", plane_dir, refusal)
        return {**row, "status": "failed", "error": str(refusal)}
    return row_from_record(row, _read_record(plane_dir), "extracted")


def fluorescence_qc_status(plane_dir: Path, settings: PipelineSettings, contrast: Contrast) -> str:
    """Save the QC notebook's fluorescence plots for a newly extracted plane (see
    :func:`run_qc.save_fluorescence_qc`) and say how that went, for the summary row: a plot
    that cannot be drawn is reported, not raised, as the extraction itself succeeded."""
    # plotting: only loaded when QC is asked for
    from .run_qc import failures, run_qc_for_plane, save_fluorescence_qc, summary_path

    try:
        run = run_qc_for_plane(plane_dir, settings)
        results = save_fluorescence_qc(run, contrast)
        photon_free = json.loads(summary_path(run).read_text())["fluorescence"]["photon_free_level"]
    except Exception as error:  # noqa: BLE001 - deliberate: QC never stops the extraction
        log.exception("No fluorescence QC for %s", plane_dir)
        return f"not saved: {error!r}"
    failed = failures(results)
    status = f"some plots failed: {', '.join(failed)}" if failed else "saved"
    if photon_free.startswith("not subtracted"):
        status += "; drawn without the photon-free level subtracted"
    return status


def variant_runs(
    subject_dir: Path,
    first_session: int,
    last_session: int,
    variant: str,
    expected_runs: int,
    alignment: MotionSource = "auto",
) -> list[RunPlane]:
    """Every registered ``run-XX/<variant>`` plane (of *alignment*, see
    ``find_registered_plane``) in the session range, in session and run order.

    Raises:
        ValueError: If *variant* is not a variant.
        RuntimeError: If there are not *expected_runs* runs.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    runs = find_run_planes(subject_dir, first_session, last_session, variant, alignment)
    require_run_count(runs, expected_runs)
    return sorted(runs, key=lambda r: (r.session, r.run))


MaskFiles = Sequence[tuple[str, str]]  # (seg file, image) alternatives relative to run-XX/


def choose_masks(
    plane_dir: Path, run_dir: Path, masks: MaskFiles, settings: PipelineSettings, overwrite: bool
) -> tuple[Path, Path, str | None]:
    """The seg file and image of the alternative of *masks* a run has (the first if it has
    none), and why it cannot be used if the run has more than one. A run with several is
    still fine when its batch run is unfinished (it is skipped for that), or when the plane
    was already extracted from one of them with the current files and settings (it is kept,
    unless *overwrite*)."""
    candidates = mask_candidates(run_dir, masks)
    found = [pair for pair in candidates if pair[0].is_file()]
    if len(found) <= 1:
        return *(found or candidates)[0], None
    if unfinished_batch_status(variant_dir_of(plane_dir)) is not None:
        return *found[0], None
    kept = None if overwrite else _current_extraction(plane_dir, found, settings)
    if kept is not None:
        return *kept, None
    names = ", ".join(str(seg.relative_to(run_dir) if seg.is_relative_to(run_dir) else seg)
                      for seg, _ in found)  # fmt: skip
    return *found[0], f"masks in more than one of {names}; keep one set"


def mask_candidates(run_dir: Path, masks: MaskFiles) -> list[tuple[Path, Path]]:
    """The (seg file, image) alternatives of *masks* in *run_dir*.

    Raises:
        TypeError: If *masks* is not a sequence of pairs.
    """
    if isinstance(masks, str) or any(len(pair) != 2 for pair in masks):
        raise TypeError(f"masks must be (seg file, image) pairs, not {masks!r}")
    return [(run_dir / seg, run_dir / image) for seg, image in masks]


def _current_extraction(
    plane_dir: Path, found: list[tuple[Path, Path]], settings: PipelineSettings
) -> tuple[Path, Path] | None:
    """The one of *found* the plane was extracted from with its current files and settings."""
    record = _read_record(plane_dir)
    for seg, image in found:
        key = extraction_key(seg, image, settings) if image.is_file() else None
        if key is not None and compare_record(record, key) == "current":
            return seg, image
    return None


def extract_run_from(
    plane_dir: Path,
    run_dir: Path,
    masks: MaskFiles,
    settings: PipelineSettings,
    overwrite: bool,
    row: dict,
) -> dict:
    """:func:`extract_run` with the alternative of *masks* the run has (:func:`choose_masks`)."""
    seg, image, ambiguous = choose_masks(plane_dir, run_dir, masks, settings, overwrite)
    if ambiguous is not None:
        return {**row, "seg_file": str(seg), "mask_image": str(image), "status": "failed",
                "error": ambiguous}  # fmt: skip
    return extract_run(plane_dir, run_dir, seg, image, settings, overwrite, row)


def extract_runs(
    runs: list[RunPlane],
    variant: str,
    masks: MaskFiles,
    settings: PipelineSettings,
    overwrite: bool = False,
    qc_contrast: Contrast | None = None,
) -> list[dict]:
    """Extract each of *runs* (``run-XX/<variant>`` planes) from the alternative of *masks*
    (paths relative to ``run-XX/``) it has.

    With *qc_contrast*, each newly extracted plane also gets the QC notebook's fluorescence
    plots in its ``quality_control/fluorescence/`` (mean image at that contrast); the row's
    ``fluorescence_qc`` says whether they were saved."""
    rows = []
    progress = ProgressLog(f"Cellpose extraction ({variant})", len(runs), log.info)
    for run in runs:
        run_dir = run_dir_of(variant_dir_of(run.plane_dir))
        row = summary_row(run.session, run.run_name, variant, run.plane_dir)
        rows.append(extract_run_from(run.plane_dir, run_dir, masks, settings, overwrite, row))
        if qc_contrast is not None and rows[-1]["status"] == "extracted":
            rows[-1]["fluorescence_qc"] = fluorescence_qc_status(
                run.plane_dir, settings, qc_contrast
            )
        log.info("ses-%d %s %s: %s", run.session, run.run_name, variant, rows[-1]["status"])
        progress.step_done()
    return rows


def extract_all(
    subject_dir: Path,
    first_session: int,
    last_session: int,
    variant: str,
    seg_relative: str,
    image_relative: str,
    settings: PipelineSettings,
    expected_runs: int,
    overwrite: bool = False,
    alignment: MotionSource = "auto",
    qc_contrast: Contrast | None = None,
) -> list[dict]:
    """:func:`extract_runs` for every :func:`variant_runs` plane, from
    ``run-XX/<seg_relative>`` drawn on ``run-XX/<image_relative>``."""
    runs = variant_runs(subject_dir, first_session, last_session, variant, expected_runs,
                        alignment)  # fmt: skip
    return extract_runs(runs, variant, [(seg_relative, image_relative)], settings, overwrite,
                        qc_contrast)  # fmt: skip


# ---- a mouse's batch from its pipeline config ----------------------------------------


@dataclass(frozen=True)
class ConfigRequest:
    """A pipeline config's batch extraction, checked: its settings and the runs it covers
    (``[exports] run_subdir`` in the session range), before anything is extracted."""

    exports: ExportSettings
    batch: BatchSettings
    settings: PipelineSettings
    runs: list[RunPlane]

    @property
    def qc_contrast(self) -> Contrast | None:
        return self.exports.contrast if self.batch.save_qc else None


def load_request(config: Path) -> ConfigRequest:
    """Read and check everything a batch extraction needs from *config*.

    Raises:
        FileNotFoundError: If *config* does not exist.
        ValueError: If it lacks ``[exports]`` or ``[batch]``, any setting is invalid, or the
            run count is not ``[exports] expected_runs``.
    """
    with Path(config).open("rb") as handle:
        document = tomllib.load(handle)
    if "exports" not in document:
        raise ValueError(f"{config} has no [exports] table")
    exports = export_settings_from_toml(document)
    batch = batch_settings_from_toml(document, config)
    settings = settings_from_toml(document)
    try:
        runs = variant_runs(
            exports.subject_dir, exports.session_first, exports.session_last,
            exports.run_subdir, exports.expected_runs, exports.alignment,
        )  # fmt: skip
    except RuntimeError as error:  # a wrong run count is the config's to fix, not a bug
        raise ValueError(str(error)) from error
    return ConfigRequest(exports, batch, settings, runs)


@dataclass(frozen=True)
class MaskCheck:
    """Which of its Cellpose files one run has, looked up once."""

    session: int
    run: str
    seg_file: Path
    mask_image: Path
    seg_found: bool
    image_found: bool
    unfinished: str | None  # the batch status of a run not yet complete
    ambiguous: str | None  # why the masks cannot be chosen (more than one alternative found)

    @property
    def state(self) -> str:
        found = "masks" if self.seg_found else "no masks"
        if self.unfinished is not None:
            return f"{found}, but batch run {self.unfinished} (skipped)"
        if self.ambiguous is not None:
            return f"{self.ambiguous} (will fail)"
        if self.seg_found and not self.image_found:
            return "masks, but no mask image (will fail)"
        return found


def check_masks(request: ConfigRequest, overwrite: bool = False) -> list[MaskCheck]:
    """Whether each run of *request* has one of the ``[batch] cellpose_seg`` alternatives in
    its ``run-XX/``, the image it was drawn on and a finished batch run. Extraction checks
    more (the alignment, masks from another TIFF, an earlier extraction from other masks)."""
    checks = []
    for run in request.runs:
        variant_dir = variant_dir_of(run.plane_dir)
        seg, image, ambiguous = choose_masks(run.plane_dir, run_dir_of(variant_dir),
                                             request.batch.cellpose_masks, request.settings,
                                             overwrite)  # fmt: skip
        checks.append(MaskCheck(run.session, run.run_name, seg, image, seg.is_file(),
                                image.is_file(), unfinished_batch_status(variant_dir),
                                ambiguous))  # fmt: skip
    return checks


def runs_not_extracted(rows: list[dict], checks: list[MaskCheck]) -> list[dict]:
    """The rows of runs that had masks (as *checks* found them) but got no traces."""
    with_masks = {(c.session, c.run) for c in checks if c.seg_found}
    return [r for r in rows
            if r["status"] in NOT_EXTRACTED and (r["session"], r["run"]) in with_masks]  # fmt: skip


def extract_request(request: ConfigRequest, overwrite: bool = False) -> list[dict]:
    """:func:`extract_runs` for the runs and masks of *request*, with the fluorescence QC
    plots if ``[batch] save_qc``."""
    return extract_runs(request.runs, request.exports.run_subdir, request.batch.cellpose_masks,
                        request.settings, overwrite, request.qc_contrast)  # fmt: skip


def write_request_summary(rows: list[dict], request: ConfigRequest) -> Path:
    """``cellpose_extraction_summary_<label>.json`` in the subject folder."""
    exports = request.exports
    return write_extraction_summary(
        rows, exports.subject_dir / f"cellpose_extraction_summary_{exports.session_label}.json"
    )


def write_request_review_pdf(rows: list[dict], request: ConfigRequest) -> Path:
    """``mask_alignment_<label>.pdf`` in the subject folder, rebuilt from the records (so
    replaced)."""
    exports, label = request.exports, request.exports.session_label
    return write_mask_alignment_pdf(
        rows, exports.subject_dir / f"mask_alignment_{label}.pdf", exports.contrast,
        f"Cellpose masks on registered mean images, {label}", overwrite=True,
    )  # fmt: skip


def format_report(rows: list[dict]) -> str:
    """The summary table, then the runs that need a look: fluorescence QC not saved, no
    traces written from their masks, masks not checked against the run's TIFF."""
    lines = [format_summary(rows)]
    for r in rows:
        if r.get("fluorescence_qc", "saved") != "saved":  # traces written; QC plots missing
            lines.append(f"Fluorescence QC for {_name(r)}: {r['fluorescence_qc']}")
    attention = [r for r in rows if r["status"] in ATTENTION]
    if attention:
        lines.append(
            f"\n{len(attention)} run(s) NEED ATTENTION (no traces written from these masks):"
        )
        lines += [f"  {_name(r)}: {r['status']}" for r in attention]
    unverified = [_name(r) for r in rows if r["source_check"] == "unverified"]
    if unverified:  # run-XX/ has no record of its TIFF, so a run-number mix-up would not show
        lines.append("Masks not checked against the run's TIFF: " + ", ".join(unverified))
    return "\n".join(lines)


def _name(row: dict) -> str:
    return f"ses-{row['session']} {row['run']}"


def write_extraction_summary(rows: list[dict], path: Path) -> Path:
    statuses = sorted({r["status"] for r in rows})
    counts = {status: sum(r["status"] == status for r in rows) for status in statuses}
    payload = {"created_utc": datetime.now(UTC).isoformat(), "counts": counts, "runs": rows}
    Path(path).write_text(json.dumps(payload, indent=2))
    return Path(path)


def format_summary(rows: list[dict]) -> str:
    header = f"{'session':>7}  {'run':>6}  {'status':<16} ROIs  shift   r_after  source"
    lines = [header]
    for r in rows:
        shift = f"{r['dy']},{r['dx']}" if r["dy"] is not None else "-"
        r_after = r["rank_correlation_after"]
        after = f"{r_after:.2f}" if r_after is not None else "-"
        rois = r["n_rois"] if r["n_rois"] is not None else "-"
        lines.append(
            f"{r['session']:>7}  {r['run']:>6}  {r['status']:<16} {rois:>4}  {shift:<6}  "
            f"{after:<7}  {r['source_check'] or '-'}"
        )
        if r["error"]:
            lines.append(f"{'':>17}{r['error']}")
    return "\n".join(lines)


# ---- review PDF: load, then draw ---------------------------------------------------


def load_review_images(row: dict, contrast: Contrast) -> dict:
    """What a review page shows, loaded from disk; missing pieces are None."""
    plane_dir = Path(row["plane_dir"])
    found = {"plane": None, "reference": None, "segmented": None, "extracted": None}
    ops = np.load(plane_dir / "ops.npy", allow_pickle=True).item()
    if "meanImg" in ops:
        found["plane"], *_ = scale_contrast(
            ops["meanImg"], contrast.black_percentile, contrast.white_percentile, contrast.gamma
        )
    if row["seg_file"] and Path(row["seg_file"]).is_file():
        found["segmented"] = load_cellpose_labels(row["seg_file"])
    if row["mask_image"] and Path(row["mask_image"]).is_file():
        found["reference"] = load_reference_image(row["mask_image"])
        if found["segmented"] is not None:  # masks drawn on a crop: shown in the full frame
            # A crop record that cannot be read also refuses the extraction, which the page
            # says; the masks are then shown as drawn.
            with contextlib.suppress(FileNotFoundError, ValueError):
                masks = masks_in_full_frame(found["segmented"], row["mask_image"])
                found["segmented"], found["reference"] = masks.labels, masks.image
    if row["status"] in {"extracted", "existing"}:
        found["extracted"] = load_plane_traces(plane_dir).labels
    return found


def draw_review_page(row: dict, images: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 7.0), facecolor="white")
    shift = f"shift dy={row['dy']}, dx={row['dx']} px"
    if images["extracted"] is not None and images["segmented"] is not None:
        plot_mask_alignment(
            images["plane"], images["segmented"], images["extracted"], axes=axes, title=shift
        )
    elif images["segmented"] is not None and images["plane"] is not None:
        if images["reference"] is not None:
            plot_masks_on(images["reference"], images["segmented"], axes[0], "Masks as drawn")
        else:
            axes[0].axis("off")
        if images["segmented"].shape == images["plane"].shape:
            plot_masks_on(images["plane"], images["segmented"], axes[1], "Same masks, unshifted")
        else:  # masks not the plane's size (e.g. on a crop whose record cannot be read)
            axes[1].axis("off")
            axes[1].set_title("Masks not the size of this plane")
    else:
        for ax in axes:
            ax.axis("off")
    if row["error"]:
        fig.text(0.5, 0.04, row["error"], ha="center", wrap=True, fontsize=10, color="firebrick")
    r_after = row["rank_correlation_after"]
    fig.suptitle(
        f"Session {row['session']} | {row['run']} | {row['variant']} | {row['status']}"
        + (f" | r = {r_after:.2f}" if r_after is not None else ""),
        fontsize=14,
        fontweight="bold",
    )
    return fig


def write_mask_alignment_pdf(
    rows: list[dict], output: Path, contrast: Contrast, title: str, overwrite: bool = False
) -> Path:
    """One page per run: masks as segmented and as shifted onto the variant's mean image;
    for a refused run, the masks on their own image and unshifted on this plane."""
    if not rows:
        raise ValueError("No runs to review")
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; pass overwrite=True to replace it")
    with PdfPages(output) as pdf:
        pdf.infodict()["Title"] = title
        progress = ProgressLog("Mask-alignment PDF", len(rows), log.info, PROGRESS_EVERY_S)
        for row in rows:
            fig = draw_review_page(row, load_review_images(row, contrast))
            pdf.savefig(fig)
            plt.close(fig)
            progress.step_done()
    return output

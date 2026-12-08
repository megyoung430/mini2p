"""Fixed-contrast mean-image exports and review PDFs across many runs."""

from __future__ import annotations

import json
import logging
import operator
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.backends.backend_pdf import PdfPages
from pydantic import BaseModel, ConfigDict

from .config import MotionSource, find_registered_plane, variant_label
from .contrast import red_green_overlay, scale_contrast
from .progress import PROGRESS_EVERY_S, ProgressLog
from .qc import suite2p_mean_images, unwrapped_region

log = logging.getLogger(__name__)
SESSION_PATTERN = re.compile(r"^ses-(\d+)_")
RUN_PATTERN = re.compile(r"^run-(\d+)$")

GREEN_PNG = "meanImg_green_functional_contrast.png"
RED_PNG = "meanImg_red_structural_contrast.png"
CHOSEN_SETTINGS_JSON = "meanImg_contrast_settings.json"
FIXED_SETTINGS_JSON = "meanImg_fixed_contrast_settings.json"


@dataclass(frozen=True)
class Contrast:
    black_percentile: float = 5.0
    white_percentile: float = 99.5
    gamma: float = 1.2

    def label(self) -> str:
        return (
            f"black {self.black_percentile:g}%, white {self.white_percentile:g}%, "
            f"gamma {self.gamma:g}"
        )


class ExportSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    subject_dir: Path
    session_first: int
    session_last: int
    expected_runs: int  # exports and PDFs refuse to run on any other count
    # The variant to export. Never "": run-XX/suite2p holds the image the Cellpose
    # masks were drawn on, which an export would overwrite.
    run_subdir: Literal[
        "with_distortion_correction/without_destriping",
        "with_distortion_correction/with_destriping",
        "without_distortion_correction/without_destriping",
        "without_distortion_correction/with_destriping",
    ]
    # Which registration of each run: "auto" takes the one aligned_* folder there is (and
    # refuses a run that has both); or "structural" / "functional".
    alignment: MotionSource = "auto"
    black_percentile: float = 5.0
    white_percentile: float = 99.5
    gamma: float = 1.2
    high_resolution_dpi: int = 400
    overwrite: bool = False  # per-run TIFF/PNG/JSON exports
    pdf_overwrite: bool = False

    @property
    def contrast(self) -> Contrast:
        return Contrast(self.black_percentile, self.white_percentile, self.gamma)

    @property
    def session_label(self) -> str:
        """Names the summary and PDFs, so each variant gets its own files."""
        label = f"{variant_label(self.run_subdir)}_aligned_{self.alignment}"
        return f"sessions-{self.session_first}-{self.session_last}_{label}"


def load_export_settings(path: Path) -> ExportSettings:
    with Path(path).open("rb") as handle:
        return export_settings_from_toml(tomllib.load(handle))


def export_settings_from_toml(document: dict) -> ExportSettings:
    """The ``[exports]`` table of a parsed config.

    Raises:
        KeyError: If the config has no ``[exports]`` table.
    """
    return ExportSettings.model_validate(document["exports"])


@dataclass(frozen=True)
class RunPlane:
    session: int
    run: int
    session_name: str
    run_name: str
    plane_dir: Path


# ---- I/O: discovery ---------------------------------------------------------------


def find_run_planes(
    subject_dir: Path,
    first_session: int,
    last_session: int,
    run_subdir: str = "",
    alignment: MotionSource = "auto",
) -> list[RunPlane]:
    """Every registered plane with an ops.npy, in order: for a variant *run_subdir*,
    ``run-*/<run_subdir>/aligned_<source>/suite2p/plane0`` (see ``find_registered_plane``);
    for ``""``, ``run-*/suite2p/plane0``."""
    found = []
    for session_dir in Path(subject_dir).glob("ses-*"):
        session_match = SESSION_PATTERN.match(session_dir.name)
        if not session_match or not first_session <= int(session_match.group(1)) <= last_session:
            continue
        for run_dir in (session_dir / "funcimg").glob("run-*"):
            run_match = RUN_PATTERN.match(run_dir.name)
            plane_dir = (
                find_registered_plane(run_dir / run_subdir, alignment)
                if run_subdir
                else run_dir / "suite2p" / "plane0"
            )
            if run_match and plane_dir is not None and (plane_dir / "ops.npy").is_file():
                found.append(
                    RunPlane(
                        int(session_match.group(1)),
                        int(run_match.group(1)),
                        session_dir.name,
                        run_dir.name,
                        plane_dir,
                    )
                )
    return sorted(found, key=lambda r: (r.session, r.run))


def require_run_count(runs: list[RunPlane], expected: int) -> None:
    if len(runs) != expected:
        raise RuntimeError(
            f"Expected {expected} runs but found {len(runs)}; inspect missing or extra runs first"
        )


def load_means(plane_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    ops = np.load(Path(plane_dir) / "ops.npy", allow_pickle=True).item()
    missing = [key for key in ("meanImg", "meanImg_chan2") if key not in ops]
    if missing:
        raise KeyError(f"{plane_dir / 'ops.npy'} is missing {missing}")
    green, red = suite2p_mean_images(ops)
    if green.shape != red.shape:
        raise ValueError(f"{plane_dir}: mean image shapes differ: {green.shape} vs {red.shape}")
    return green, red


# ---- I/O: per-run mean-image export -----------------------------------------------


def _save_unless_present(path: Path, save: Callable[[Path], None], overwrite: bool) -> str:
    if path.exists() and not overwrite:
        return "existing"
    save(path)
    return "saved"


def export_mean_images(
    plane_dir: Path, contrast: Contrast, overwrite: bool = False
) -> dict[str, str]:
    """Raw float TIFFs, contrast PNGs, an overlay and a settings JSON beside ops.npy.

    With functional_chan=2 Suite2p stores physical green channel 2 in meanImg and
    physical red channel 1 in meanImg_chan2.
    """
    plane_dir = Path(plane_dir)
    green_raw, red_raw = load_means(plane_dir)
    args = (contrast.black_percentile, contrast.white_percentile, contrast.gamma)
    green, green_black, green_white = scale_contrast(green_raw, *args)
    red, red_black, red_white = scale_contrast(red_raw, *args)
    outputs = {
        "green raw TIFF": plane_dir / "meanImg_green_functional_raw.tif",
        "red raw TIFF": plane_dir / "meanImg_red_structural_raw.tif",
        "green contrast PNG": plane_dir / GREEN_PNG,
        "red contrast PNG": plane_dir / RED_PNG,
        "overlay contrast PNG": plane_dir / "meanImg_red_green_overlay_contrast.png",
    }
    savers = {
        "green raw TIFF": lambda p: tifffile.imwrite(p, green_raw, photometric="minisblack"),
        "red raw TIFF": lambda p: tifffile.imwrite(p, red_raw, photometric="minisblack"),
        "green contrast PNG": lambda p: plt.imsave(p, green, cmap="gray", vmin=0, vmax=1),
        "red contrast PNG": lambda p: plt.imsave(p, red, cmap="gray", vmin=0, vmax=1),
        "overlay contrast PNG": lambda p: plt.imsave(
            p, red_green_overlay(red, green), vmin=0, vmax=1
        ),
    }
    states = {
        label: _save_unless_present(outputs[label], savers[label], overwrite) for label in outputs
    }
    record = {
        "ops_path": str(plane_dir / "ops.npy"),
        "black_percentile": contrast.black_percentile,
        "white_percentile": contrast.white_percentile,
        "gamma": contrast.gamma,
        "green_functional_physical_channel_2": {
            "suite2p_key": "meanImg",
            "black_value": green_black,
            "white_value": green_white,
        },
        "red_structural_physical_channel_1": {
            "suite2p_key": "meanImg_chan2",
            "black_value": red_black,
            "white_value": red_white,
        },
        "outputs": {label: str(path) for label, path in outputs.items()},
    }
    states["settings JSON"] = _save_unless_present(
        plane_dir / FIXED_SETTINGS_JSON,
        lambda p: p.write_text(json.dumps(record, indent=2)),
        overwrite,
    )
    return states


FIXED_CROPPED_SETTINGS_JSON = "meanImg_cropped_fixed_contrast_settings.json"


def cropped_export_paths(plane_dir: Path) -> dict[str, Path]:
    """The fixed-contrast cropped exports' files: named apart from the QC notebook's
    hand-tuned ``meanImg_cropped_*`` files, which they must never replace."""
    plane_dir = Path(plane_dir)
    return {
        "green PNG": plane_dir / "meanImg_cropped_green_functional_contrast.png",
        "red PNG": plane_dir / "meanImg_cropped_red_structural_contrast.png",
        "green raw TIFF": plane_dir / "meanImg_cropped_green_functional_raw.tif",
        "red raw TIFF": plane_dir / "meanImg_cropped_red_structural_raw.tif",
        "settings JSON": plane_dir / FIXED_CROPPED_SETTINGS_JSON,
    }


def cropped_means(ops: dict, contrast: Contrast) -> tuple[dict, dict]:
    """The green and red mean images cropped to the region no frame's registration shifts
    wrap into (``qc.unwrapped_region``), scaled for display with the contrast taken over
    the crop, and the record of the crop and contrast.

    Raises:
        KeyError, ValueError: If *ops* lacks registration shifts or they leave no region.
    """
    green_raw, red_raw = suite2p_mean_images(ops)
    rows, cols = crop_within(unwrapped_region(ops), green_raw.shape)
    images, record = (
        {},
        {
            "rows": [rows.start, rows.stop],
            "columns": [cols.start, cols.stop],
            "full_shape": [int(n) for n in green_raw.shape],
            "note": "rows/columns: crop of the full registered frame (Python slice, end excluded)",
        },
    )
    for name, raw in (("green", green_raw), ("red", red_raw)):
        images[f"{name} raw"] = np.asarray(raw[rows, cols], dtype=np.float32)
        images[f"{name} display"], record[name] = scaled_with_record(
            images[f"{name} raw"], contrast
        )
    return images, record


def export_cropped_mean_images(plane_dir: Path, contrast: Contrast, overwrite: bool = False) -> str:
    """The fixed-contrast mean images cropped as :func:`cropped_means` crops them, beside
    ``ops.npy`` (:func:`cropped_export_paths`). Returns ``"saved"``, ``"existing"`` (all
    files there and not *overwrite*), or ``"not cropped: <why>"`` for a plane whose shifts
    give no region, which is logged as a warning and leaves the other runs' exports alone.
    """
    plane_dir = Path(plane_dir)
    paths = cropped_export_paths(plane_dir)
    if not overwrite and all(path.exists() for path in paths.values()):
        return "existing"
    ops = np.load(plane_dir / "ops.npy", allow_pickle=True).item()
    try:
        images, record = cropped_means(ops, contrast)
    except (KeyError, ValueError) as error:
        log.warning("%s: not cropped: %s", plane_dir, error)
        return f"not cropped: {error}"
    record["ops_path"] = str(plane_dir / "ops.npy")
    for name in ("green", "red"):
        plt.imsave(paths[f"{name} PNG"], images[f"{name} display"], cmap="gray", vmin=0, vmax=1)
        tifffile.imwrite(paths[f"{name} raw TIFF"], images[f"{name} raw"])
    paths["settings JSON"].write_text(json.dumps(record, indent=2))  # last: marks it done
    return "saved"


def export_all_mean_images(
    runs: list[RunPlane],
    subject_dir: Path,
    label: str,
    contrast: Contrast,
    overwrite: bool = False,
) -> Path:
    """Export every run's mean images, full and cropped (:func:`export_mean_images`,
    :func:`export_cropped_mean_images`); write ``meanImg_export_summary_<label>.json``."""
    summary = []
    progress = ProgressLog("Mean-image exports", len(runs), log.info, PROGRESS_EVERY_S)
    for index, run in enumerate(runs, start=1):
        states = export_mean_images(run.plane_dir, contrast, overwrite)
        states["cropped"] = export_cropped_mean_images(run.plane_dir, contrast, overwrite)
        summary.append(
            {
                "session": run.session,
                "run": run.run_name,
                "plane_dir": str(run.plane_dir),
                "states": states,
            }
        )
        log.info("[%02d/%02d] ses-%d %s: %s", index, len(runs), run.session, run.run_name, states)
        progress.step_done()
    path = Path(subject_dir) / f"meanImg_export_summary_{label}.json"
    path.write_text(
        json.dumps(
            {
                "run_count": len(summary),
                "black_percentile": contrast.black_percentile,
                "white_percentile": contrast.white_percentile,
                "gamma": contrast.gamma,
                "runs": summary,
            },
            indent=2,
        )
    )
    return path


def scaled_with_record(raw: np.ndarray, contrast: Contrast) -> tuple[np.ndarray, dict]:
    """The image scaled to 0-1 for display, and the record of how: the percentiles and
    gamma asked for, and the black and white values they gave on this image."""
    display, black, white = scale_contrast(
        raw, contrast.black_percentile, contrast.white_percentile, contrast.gamma
    )
    return display, {
        "black_percentile": contrast.black_percentile,
        "white_percentile": contrast.white_percentile,
        "gamma": contrast.gamma,
        "black_value": float(black),
        "white_value": float(white),
    }


def save_contrast_choice(
    plane_dir: Path,
    green_raw: np.ndarray,
    red_raw: np.ndarray,
    green: Contrast,
    red: Contrast,
) -> dict[str, Path]:
    """Save hand-tuned display images beside ops.npy, plus the unscaled means as TIFFs."""
    plane_dir = Path(plane_dir)
    green_display, green_record = scaled_with_record(green_raw, green)
    red_display, red_record = scaled_with_record(red_raw, red)
    paths = {
        "green PNG": plane_dir / "meanImg_green_contrast.png",
        "red PNG": plane_dir / "meanImg_red_contrast.png",
        "overlay PNG": plane_dir / "meanImg_red_green_overlay.png",
        "green raw TIFF": plane_dir / "meanImg_green_raw.tif",
        "red raw TIFF": plane_dir / "meanImg_red_raw.tif",
        "settings JSON": plane_dir / CHOSEN_SETTINGS_JSON,
    }
    plt.imsave(paths["green PNG"], green_display, cmap="gray", vmin=0, vmax=1)
    plt.imsave(paths["red PNG"], red_display, cmap="gray", vmin=0, vmax=1)
    plt.imsave(paths["overlay PNG"], red_green_overlay(red_display, green_display), vmin=0, vmax=1)
    tifffile.imwrite(paths["green raw TIFF"], np.asarray(green_raw, dtype=np.float32))
    tifffile.imwrite(paths["red raw TIFF"], np.asarray(red_raw, dtype=np.float32))
    record = {"green": green_record, "red": red_record}
    paths["settings JSON"].write_text(json.dumps(record, indent=2))
    return paths


CROPPED_RECORD_JSON = "meanImg_cropped.json"


def qc_cropped_paths(plane_dir: Path) -> dict[str, Path]:
    """The QC notebook's hand-tuned cropped mean images and the record of their crop."""
    plane_dir = Path(plane_dir)
    paths = {"crop JSON": plane_dir / CROPPED_RECORD_JSON}
    for name in ("green", "red"):
        paths[f"{name} PNG"] = plane_dir / f"meanImg_cropped_{name}_contrast.png"
        paths[f"{name} raw TIFF"] = plane_dir / f"meanImg_cropped_{name}_raw.tif"
    return paths


def _crop_record_names() -> dict[str, str]:
    """Each cropped mean image's file name, and the name of the record of its crop."""
    names = {}
    for paths, record in ((cropped_export_paths(Path()), "settings JSON"),
                          (qc_cropped_paths(Path()), "crop JSON")):  # fmt: skip
        names |= {p.name: paths[record].name for key, p in paths.items() if key != record}
    return names


# A cropped mean image (by file name) and the record of its crop written beside it.
CROP_RECORD_OF = _crop_record_names()


def crop_within(region: tuple[slice, slice], shape: tuple[int, int]) -> tuple[slice, slice]:
    """*region* as plain-int, step-1 slices that lie inside an image of *shape*.

    Raises:
        ValueError: If a slice has a step, a negative or out-of-range bound, or leaves nothing.
    """
    if len(region) != 2 or not all(isinstance(part, slice) for part in region):
        raise ValueError(f"The crop must be (rows, columns) slices, not {region!r}")
    checked = []
    for part, size in zip(region, shape, strict=True):
        # operator.index takes Python and numpy integers and refuses floats and bools
        if isinstance(part.start, bool) or isinstance(part.stop, bool):
            raise ValueError(f"The crop {region} must have integer bounds")
        try:
            start = 0 if part.start is None else operator.index(part.start)
            stop = size if part.stop is None else operator.index(part.stop)
        except TypeError as error:
            raise ValueError(f"The crop {region} must have integer bounds") from error
        if part.step not in (None, 1):
            raise ValueError(f"The crop {region} must not skip pixels (step {part.step})")
        if start < 0 or stop > size:
            raise ValueError(f"The crop {region} reaches outside the {tuple(shape)} image")
        if stop <= start:
            raise ValueError(f"The crop {region} leaves nothing of a {tuple(shape)} image")
        checked.append(slice(start, stop))
    return checked[0], checked[1]


def save_cropped_contrast_choice(
    plane_dir: Path,
    green_raw: np.ndarray,
    red_raw: np.ndarray,
    green: Contrast,
    red: Contrast,
    region: tuple[slice, slice],
) -> dict[str, Path]:
    """The mean images cropped to *region*, beside ops.npy: display PNGs and raw TIFFs.

    The contrast percentiles are taken over the cropped image, so the wrapped band the crop
    removes does not set them. The record keeps the crop (Python slices of the full frame,
    end excluded) and each channel's contrast. Everything is checked before anything is
    written.
    """
    plane_dir = Path(plane_dir)
    full_shape = np.shape(green_raw)
    if np.shape(red_raw) != full_shape or len(full_shape) != 2:
        raise ValueError(
            f"The green and red mean images must be 2-D and of one shape: "
            f"{np.shape(green_raw)}, {np.shape(red_raw)}"
        )
    rows, cols = crop_within(region, full_shape)
    record = {
        "rows": [rows.start, rows.stop],
        "columns": [cols.start, cols.stop],
        "full_shape": [int(n) for n in full_shape],
        "note": "rows/columns: the crop of the full registered frame (Python slice, end excluded)",
    }
    cropped, displays = {}, {}
    for name, raw, contrast in (("green", green_raw, green), ("red", red_raw, red)):
        cropped[name] = np.asarray(raw)[rows, cols]
        displays[name], record[name] = scaled_with_record(cropped[name], contrast)
    text = json.dumps(record, indent=2)
    paths = qc_cropped_paths(plane_dir)
    for name in ("green", "red"):
        plt.imsave(paths[f"{name} PNG"], displays[name], cmap="gray", vmin=0, vmax=1)
        tifffile.imwrite(paths[f"{name} raw TIFF"], cropped[name].astype(np.float32))
    paths["crop JSON"].write_text(text)
    return paths


def _saved_contrast_record(plane_dir: Path) -> dict:
    path = Path(plane_dir) / CHOSEN_SETTINGS_JSON
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved contrast choice at {path}. Save the contrast for this plane first "
            "(the QC notebook cell that calls save_contrast_choice)"
        )
    return json.loads(path.read_text())


def load_contrast_choice(plane_dir: Path) -> dict[str, Contrast]:
    """The green and red contrast saved by ``save_contrast_choice`` for this plane."""
    record = _saved_contrast_record(plane_dir)
    return {
        name: Contrast(
            record[name]["black_percentile"],
            record[name]["white_percentile"],
            record[name]["gamma"],
        )
        for name in ("green", "red")
    }


def with_saved_contrast(plane_dir: Path, image: np.ndarray, channel: str) -> np.ndarray:
    """``image`` scaled as in the plane's saved ``meanImg_<channel>_contrast.png``.

    Refuses if ``image`` is not the mean image the contrast was saved for (its black
    and white values differ), e.g. after registration was re-run.
    """
    saved = _saved_contrast_record(plane_dir)[channel]
    display, black, white = scale_contrast(
        image, saved["black_percentile"], saved["white_percentile"], saved["gamma"]
    )
    if not np.allclose([black, white], [saved["black_value"], saved["white_value"]], rtol=1e-4):
        raise ValueError(
            f"The {channel} contrast in {Path(plane_dir) / CHOSEN_SETTINGS_JSON} was saved for a "
            "different mean image (black/white values differ); save the contrast again"
        )
    return display


# ---- I/O: review PDFs -------------------------------------------------------------


def runs_with_both_settings_files(runs: list[RunPlane]) -> list[RunPlane]:
    return [
        r
        for r in runs
        if (r.plane_dir / CHOSEN_SETTINGS_JSON).is_file()
        and (r.plane_dir / FIXED_SETTINGS_JSON).is_file()
    ]


def _refuse_overwrite(path: Path, overwrite: bool) -> None:
    if Path(path).exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")


def write_comparison_pdf(
    runs: list[RunPlane], output: Path, contrast: Contrast, title: str, overwrite: bool = False
) -> Path:
    """One landscape page per run: exported green and red contrast PNGs side by side."""
    missing = [
        str(r.plane_dir / name)
        for r in runs
        for name in (GREEN_PNG, RED_PNG)
        if not (r.plane_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError("Run export_all_mean_images first. Missing:\n" + "\n".join(missing))
    _refuse_overwrite(output, overwrite)
    with PdfPages(output) as pdf:
        info = pdf.infodict()
        info["Title"], info["Author"] = title, "Mini2P preprocessing pipeline"
        info["Subject"] = f"Suite2p green and red mean images; {contrast.label()}"
        progress = ProgressLog("Comparison PDF", len(runs), log.info, PROGRESS_EVERY_S)
        for page, run in enumerate(runs, start=1):
            fig, axes = plt.subplots(1, 2, figsize=(11.69, 7.25), facecolor="white")
            fig.subplots_adjust(left=0.035, right=0.965, bottom=0.075, top=0.84, wspace=0.045)
            fig.suptitle(
                f"Session {run.session} | {run.run_name}", fontsize=19, fontweight="bold", y=0.955
            )
            fig.text(
                0.5,
                0.905,
                f"{run.session_name}  |  fixed contrast: {contrast.label()}",
                ha="center",
                va="center",
                fontsize=10.5,
                color="0.30",
            )
            panels = [
                (GREEN_PNG, "Green functional\nphysical channel 2 | Suite2p meanImg"),
                (RED_PNG, "Red structural\nphysical channel 1 | Suite2p meanImg_chan2"),
            ]
            for ax, (name, panel_title) in zip(axes, panels, strict=True):
                ax.imshow(
                    plt.imread(run.plane_dir / name),
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )
                ax.set_title(panel_title, fontsize=12, pad=10)
                ax.axis("off")
            fig.text(
                0.5,
                0.025,
                f"Page {page} of {len(runs)}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="0.45",
            )
            pdf.savefig(fig, dpi=180, facecolor="white")
            plt.close(fig)
            progress.step_done()
    return Path(output)


def write_high_resolution_pdf(
    runs: list[RunPlane],
    output: Path,
    contrast: Contrast,
    title: str,
    dpi: int = 400,
    overwrite: bool = False,
) -> Path:
    """Two portrait pages per run (green then red), contrast recomputed from ops.npy."""
    _refuse_overwrite(output, overwrite)
    n_pages = 2 * len(runs)
    args = (contrast.black_percentile, contrast.white_percentile, contrast.gamma)
    with PdfPages(output) as pdf:
        info = pdf.infodict()
        info["Title"], info["Author"] = title, "Mini2P preprocessing pipeline"
        info["Subject"] = (
            f"{n_pages} pages: green then red for each of {len(runs)} runs; {contrast.label()}"
        )
        page = 0
        progress = ProgressLog("High-resolution PDF", len(runs), log.info, PROGRESS_EVERY_S)
        for run in runs:
            green_raw, red_raw = load_means(run.plane_dir)
            channel_pages = [
                (
                    *scale_contrast(green_raw, *args),
                    "Green functional",
                    "Physical channel 2 | Suite2p meanImg",
                    "#2d7f4f",
                ),
                (
                    *scale_contrast(red_raw, *args),
                    "Red structural",
                    "Physical channel 1 | Suite2p meanImg_chan2",
                    "#9b3a3a",
                ),
            ]
            for image, black, white, channel_title, detail, accent in channel_pages:
                page += 1
                fig = plt.figure(figsize=(8.5, 11), facecolor="white")
                ax = fig.add_axes([0.045, 0.115, 0.91, 0.73])
                ax.imshow(
                    image, cmap="gray", vmin=0, vmax=1, interpolation="nearest", aspect="equal"
                )
                ax.axis("off")
                fig.text(
                    0.5,
                    0.955,
                    f"Session {run.session} | {run.run_name}",
                    ha="center",
                    va="top",
                    fontsize=22,
                    fontweight="bold",
                )
                fig.text(
                    0.5,
                    0.905,
                    channel_title,
                    ha="center",
                    va="top",
                    fontsize=18,
                    fontweight="bold",
                    color=accent,
                )
                fig.text(0.5, 0.865, detail, ha="center", va="top", fontsize=11, color="0.25")
                fig.text(
                    0.5,
                    0.075,
                    f"{run.session_name} | values {black:.3g}-{white:.3g} | {contrast.label()}",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="0.35",
                )
                fig.text(
                    0.5,
                    0.035,
                    f"Page {page} of {n_pages}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="0.50",
                )
                pdf.savefig(fig, dpi=dpi, facecolor="white", bbox_inches=None)
                plt.close(fig)
            progress.step_done()
    return Path(output)

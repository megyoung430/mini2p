"""Fluorescence extraction from Cellpose masks on the Suite2p registered binaries.

Third step of the workflow, after registration and Cellpose segmentation of a
registered mean image: this plane's own, or another registration's if the masks
are first aligned (see alignment.py). Suite2p's own outputs in the plane folder
(F, Fneu, stat, iscell, spks and, with two channels, F_chan2 and Fneu_chan2) are
replaced.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import suite2p
import torch
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from scipy.stats import skew
from suite2p.detection import roi_stats
from suite2p.extraction import oasis
from suite2p.extraction.extract import extraction_wrapper
from suite2p.extraction.masks import create_masks

from .alignment import align_labels, load_reference_image
from .config import FluorescenceSettings, PipelineSettings
from .exports import CROP_RECORD_OF
from .fluorescence import baseline, neuropil_correct
from .registration import resolve_registered_binary
from .rois import masks_to_stat

log = logging.getLogger(__name__)
EXTRACTION_RECORD = "cellpose_extraction.json"
RED_TRACE_FILES = ("F_chan2", "Fneu_chan2")


@dataclass(frozen=True)
class ExtractionResult:
    stat: np.ndarray
    f: np.ndarray
    fneu: np.ndarray
    f_chan2: np.ndarray | None
    fneu_chan2: np.ndarray | None
    iscell: np.ndarray
    spks: np.ndarray


# ---- analysis: pure steps ---------------------------------------------------------


def build_stat(labels: np.ndarray, ly: int, lx: int, diameter: int) -> np.ndarray:
    """Suite2p stat for every Cellpose ROI, with none removed.

    ``median=True`` normalises ROI sizes to the median of all ROIs, as Suite2p does
    for its own Cellpose detection. The default overlap limit stays because it is
    what fills in each ROI's ``overlap`` field; Cellpose labels cannot overlap, so
    it never removes one, and the count check below makes sure of that.
    """
    entries = masks_to_stat(labels)
    stat = roi_stats(np.array(entries), ly, lx, diameter=[diameter, diameter], median=True)
    if len(stat) != len(entries):
        raise RuntimeError(f"roi_stats kept {len(stat)} of {len(entries)} Cellpose ROIs")
    return stat


class ExtractionRefused(ValueError):
    """The inputs do not fit this plane (masks, image or plane); nothing was written."""


def classify_rois(
    stat: np.ndarray, f: np.ndarray, fneu: np.ndarray, coefficient: float
) -> np.ndarray:
    """Suite2p's built-in classifier, with the activity features Suite2p adds first.

    Like Suite2p's pipeline, this stores ``snr``, ``skew`` and ``std`` of the
    neuropil-corrected trace in each stat entry; without them the classifier
    silently uses ROI shape alone. It was trained on Suite2p-detected ROIs, so
    its scores on Cellpose ROIs are advisory.
    """
    delta = neuropil_correct(f, fneu, coefficient)
    flat = np.flatnonzero(delta.var(axis=1) == 0)
    if flat.size:
        # A constant trace gives NaN features that the classifier still scores highly;
        # it usually means the ROI sits in a cropped or saturated part of the image.
        raise ExtractionRefused(
            f"ROIs {flat.tolist()} have constant traces; remove them from the Cellpose masks"
        )
    snr = 1 - 0.5 * np.diff(delta, axis=1).var(axis=1) / delta.var(axis=1)
    sk, sd = skew(delta, axis=1), np.std(delta, axis=1)
    for roi, values in zip(stat, zip(snr, sk, sd, strict=True), strict=True):
        roi["snr"], roi["skew"], roi["std"] = (float(v) for v in values)
    return suite2p.classify(stat=stat, classfile=suite2p.classification.builtin_classfile)


def deconvolve(
    f: np.ndarray, fneu: np.ndarray, fs_hz: float, fl: FluorescenceSettings
) -> np.ndarray:
    """OASIS spikes from Suite2p's baseline-subtracted trace ΔF (not ΔF/F0)."""
    f_corr = neuropil_correct(f, fneu, fl.neuropil_coefficient)
    delta_f = f_corr - baseline(f_corr, fs_hz, fl)
    return oasis(F=delta_f, batch_size=fl.batch_size, tau=fl.tau_s, fs=fs_hz)


def updated_ops(ops: dict, fl: FluorescenceSettings) -> dict:
    """``ops`` with the settings used here, nested as Suite2p 1.x and its GUI read them.

    The flat keys are kept in step for analysis code that reads ``ops["baseline"]``.
    """
    ops = dict(ops)
    ops["extraction"] = {
        **ops.get("extraction", {}),
        "neuropil_coefficient": fl.neuropil_coefficient,
    }
    preprocess = {
        "baseline": fl.baseline,
        "win_baseline": fl.win_baseline_s,
        "sig_baseline": fl.sig_baseline_frames,
        "prctile_baseline": fl.prctile_baseline,
    }
    ops["dcnv_preprocess"] = {**ops.get("dcnv_preprocess", {}), **preprocess}
    ops.update(preprocess, neucoeff=fl.neuropil_coefficient, tau=fl.tau_s)
    return ops


# ---- I/O --------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cellpose_labels(seg_file: Path) -> np.ndarray:
    """The label image from a Cellpose ``*_seg.npy`` file (0 = background)."""
    seg = np.load(seg_file, allow_pickle=True).item()
    if "masks" not in seg:
        raise KeyError(f"{seg_file} has no 'masks' entry; is it a Cellpose _seg.npy file?")
    return np.asarray(seg["masks"])


def registered_binaries(ops: dict, plane_dir: Path) -> tuple[Path, Path | None]:
    """Green and (for two-channel planes) red registered binaries, wherever ops puts them."""
    if "nchannels" not in ops:
        raise KeyError(f"ops.npy in {plane_dir} has no 'nchannels'; cannot tell if red exists")
    green = resolve_registered_binary(ops, plane_dir, "reg_file", "data.bin")
    if int(ops["nchannels"]) < 2:
        return green, None
    return green, resolve_registered_binary(ops, plane_dir, "reg_file_chan2", "data_chan2.bin")


def _check_plane(labels: np.ndarray, ops: dict, settings: PipelineSettings, plane_dir: Path):
    shape = (int(ops["Ly"]), int(ops["Lx"]))
    if labels.shape != shape:
        raise ValueError(
            f"Mask shape {labels.shape} differs from the registered movie shape {shape} in "
            f"{plane_dir}; segment the mean image of this plane"
        )
    fs_config = settings.registration.fs_hz
    if not np.isclose(float(ops["fs"]), fs_config):
        raise ValueError(f"ops fs={ops['fs']} but config registration.fs_hz={fs_config}")


def extract_traces(
    labels: np.ndarray, ops: dict, plane_dir: Path, settings: PipelineSettings
) -> ExtractionResult:
    """Extract both channels with identical masks, then classify and deconvolve."""
    _check_plane(labels, ops, settings, plane_dir)
    fl = settings.fluorescence
    ly, lx, fs = int(ops["Ly"]), int(ops["Lx"]), float(ops["fs"])
    green_bin, red_bin = registered_binaries(ops, Path(plane_dir))
    stat = build_stat(labels, ly, lx, settings.registration.diameter_px)
    cell_masks, neuropil_masks = create_masks(stat, Ly=ly, Lx=lx)
    f, fneu, f2, fneu2 = extraction_wrapper(
        stat,
        suite2p.io.BinaryFile(ly, lx, green_bin),
        f_reg_chan2=suite2p.io.BinaryFile(ly, lx, red_bin) if red_bin else None,
        cell_masks=cell_masks,
        neuropil_masks=neuropil_masks,
        settings={"batch_size": fl.batch_size},
        device=torch.device(fl.torch_device),
    )
    iscell = classify_rois(stat, f, fneu, fl.neuropil_coefficient)
    spks = deconvolve(f, fneu, fs, fl)
    return ExtractionResult(stat, f, fneu, f2, fneu2, iscell, spks)


def _replace_files(
    plane_dir: Path, arrays: dict[str, object], record: dict, remove: tuple[str, ...] = ()
) -> None:
    """Write every file under a temporary name, then swap them in.

    A failure while writing removes the temporary files and leaves the existing
    outputs untouched. Files named in ``remove`` (stale outputs that would no
    longer match) are deleted only once everything is written, just before the
    swap; the record is swapped in last.
    """
    staged: list[tuple[Path, Path]] = []
    try:
        for name, value in arrays.items():
            tmp = plane_dir / f"{name}.tmp.npy"
            staged.append((tmp, plane_dir / f"{name}.npy"))
            np.save(tmp, value, allow_pickle=True)
        tmp = plane_dir / f"{EXTRACTION_RECORD}.tmp"
        staged.append((tmp, plane_dir / EXTRACTION_RECORD))
        tmp.write_text(json.dumps(record, indent=2))
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise
    for name in remove:
        (plane_dir / f"{name}.npy").unlink(missing_ok=True)
    for tmp, final in staged:
        os.replace(tmp, final)


def write_extraction(
    result: ExtractionResult,
    ops: dict,
    plane_dir: Path,
    seg_file: Path,
    settings: PipelineSettings,
    mask_image: Path | None = None,
    alignment: dict | None = None,
) -> None:
    plane_dir = Path(plane_dir)
    fl = settings.fluorescence
    arrays = {
        "F": result.f,
        "Fneu": result.fneu,
        "iscell": result.iscell,
        "spks": result.spks,
        "stat": result.stat,
        "ops": updated_ops(ops, fl),
    }
    two_channel = result.f_chan2 is not None
    if two_channel:
        arrays.update({"F_chan2": result.f_chan2, "Fneu_chan2": result.fneu_chan2})
    record = {
        "seg_file": str(Path(seg_file).resolve()),
        "seg_sha256": file_sha256(seg_file),
        "mask_image": str(Path(mask_image).resolve()) if mask_image else None,
        "mask_image_sha256": file_sha256(mask_image) if mask_image else None,
        **(crop_record_key(mask_image) if mask_image else {}),
        "mask_alignment": alignment,
        "n_rois": int(len(result.stat)),
        "channels": 2 if two_channel else 1,
        "fluorescence_settings": fl.model_dump(),
        "diameter_px": settings.registration.diameter_px,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    # Red traces from an earlier segmentation would no longer match these ROIs.
    _replace_files(plane_dir, arrays, record, remove=() if two_channel else RED_TRACE_FILES)


class CropRecord(BaseModel):
    """Where a cropped mean image was cut from its full frame (Python slices, end excluded),
    as the exports and the QC notebook record it."""

    model_config = ConfigDict(extra="ignore")
    rows: tuple[int, int]
    columns: tuple[int, int]
    full_shape: tuple[int, int]

    @model_validator(mode="after")
    def _inside_the_frame(self) -> CropRecord:
        bounds = ((self.rows, self.full_shape[0], "rows"),
                  (self.columns, self.full_shape[1], "columns"))  # fmt: skip
        for (start, stop), size, name in bounds:
            if not 0 <= start < stop <= size:
                raise ValueError(f"crop {name} {start}-{stop} do not lie in a frame of {size}")
        return self

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows[1] - self.rows[0], self.columns[1] - self.columns[0])


def load_crop_record(mask_image: Path) -> CropRecord | None:
    """The crop of a cropped mean image, or None for an image that is not one of them
    (``exports.CROP_RECORD_OF``).

    Raises:
        FileNotFoundError: If it is a cropped image but its crop record is missing.
        ValueError: If the record does not describe a crop of its frame.
    """
    record_name = CROP_RECORD_OF.get(Path(mask_image).name)
    if record_name is None:
        return None
    path = Path(mask_image).with_name(record_name)
    if not path.is_file():
        raise FileNotFoundError(f"{Path(mask_image).name} is a cropped mean image, but its crop "
                                f"record {path} is missing")  # fmt: skip
    try:
        return CropRecord.model_validate_json(path.read_text())
    except ValidationError as error:
        raise ValueError(f"{path} is not a crop record: {error}") from error


def crop_record_key(mask_image: Path) -> dict:
    """For masks drawn on a cropped mean image, the hash of its crop record (an extraction
    from them depends on it), else nothing."""
    record_name = CROP_RECORD_OF.get(Path(mask_image).name)
    record = Path(mask_image).with_name(record_name) if record_name else None
    if record is None or not record.is_file():
        return {}
    return {"crop_record_sha256": file_sha256(record)}


@dataclass(frozen=True)
class MasksInFrame:
    """Masks and the image they were drawn on, in the full frame; ``covered`` marks the
    image's own pixels (None: all), ``crop`` where a cropped image was put back."""

    labels: np.ndarray
    image: np.ndarray
    covered: np.ndarray | None = None
    crop: CropRecord | None = None


def uncrop(labels: np.ndarray, image: np.ndarray, crop: CropRecord) -> MasksInFrame:
    """Masks drawn on a cropped image, and the image, put back in the full frame the crop
    was taken from. Outside the crop the image is filled with its median (only to find the
    shift; the match is scored on the crop alone, ``covered``).

    Raises:
        ValueError: If the masks or the image are not the size of the crop.
    """
    for name, array in (("masks", labels), ("image", image)):
        if array.shape != crop.shape:
            raise ValueError(
                f"The {name} ({array.shape}) are not the size of their crop {crop.shape}, "
                f"rows {crop.rows} and columns {crop.columns}"
            )
    region = (slice(*crop.rows), slice(*crop.columns))
    full_labels = np.zeros(crop.full_shape, labels.dtype)
    full_labels[region] = labels
    full_image = np.full(crop.full_shape, np.median(image), np.float32)
    full_image[region] = image
    covered = np.zeros(crop.full_shape, bool)
    covered[region] = True
    return MasksInFrame(full_labels, full_image, covered, crop)


def masks_in_full_frame(labels: np.ndarray, mask_image: Path) -> MasksInFrame:
    """The masks and the image they were drawn on (whole, or a cropped mean image put back
    in the full frame, :func:`uncrop`)."""
    image = load_reference_image(mask_image)
    crop = load_crop_record(mask_image)
    return MasksInFrame(labels, image) if crop is None else uncrop(labels, image, crop)


def align_to_plane(
    labels: np.ndarray, mask_image: Path, ops: dict, settings: PipelineSettings
) -> tuple[np.ndarray, dict]:
    """Shift masks drawn on ``mask_image`` (whole or a cropped mean image) onto this
    plane's own mean image."""
    masks = masks_in_full_frame(labels, mask_image)
    aligned, report = align_masks(
        masks.labels, masks.image, ops, settings.fluorescence,
        settings.registration.diameter_px, masks.covered,
    )  # fmt: skip
    if masks.crop is not None:
        report["drawn_on_crop"] = {"rows": list(masks.crop.rows),
                                   "columns": list(masks.crop.columns)}  # fmt: skip
    return aligned, report


def align_masks(
    labels: np.ndarray,
    mask_image: np.ndarray,
    ops: dict,
    fl: FluorescenceSettings,
    diameter_px: int,
    mask_covered: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Shift masks drawn on *mask_image* onto the plane's own mean image (``ops['meanImg']``)
    with the ``[fluorescence]`` mask limits, logging the shift and any masks dropped;
    *mask_covered* marks the pixels *mask_image* really covers (default all).

    Raises:
        KeyError: If ops has no mean image.
        ValueError: If one shift cannot align the masks (``alignment.align_labels``).
    """
    if "meanImg" not in ops:
        raise KeyError("ops.npy has no 'meanImg' to align the masks to; was it registered?")
    aligned, report = align_labels(
        labels,
        mask_image,
        np.asarray(ops["meanImg"], dtype=np.float32),
        max_shift_px=fl.mask_max_shift_px,
        tolerance_px=fl.mask_shift_tolerance_px,
        min_correlation=fl.mask_min_correlation,
        min_retained_fraction=fl.mask_min_retained_fraction,
        background_sigma_px=2.0 * diameter_px,
        mask_valid=mask_covered,
    )
    log.info(
        "Masks shifted by dy=%d, dx=%d px (rank correlation %.3f -> %.3f)",
        report["dy"],
        report["dx"],
        report["rank_correlation_before"],
        report["rank_correlation_after"],
    )
    if report["quadrants_used"] < 2:
        log.warning(
            "Only %d image quadrant(s) had enough structure to check the shift is uniform",
            report["quadrants_used"],
        )
    if report["dropped_labels"]:
        log.warning("Masks dropped, mostly pushed off the image: %s", report["dropped_labels"])
    return aligned, report


def run_cellpose_extraction(
    seg_file: Path, plane_dir: Path, settings: PipelineSettings, mask_image: Path | None = None
) -> ExtractionResult:
    """Extract from Cellpose masks and replace the plane's Suite2p trace files.

    Raises ``ExtractionRefused``, writing nothing, if the inputs do not fit the plane.

    ``mask_image`` is the image the masks were drawn on, when that comes from a
    different registration of the recording; the masks are then shifted onto this
    plane's mean image first, and the shift is recorded.
    """
    plane_dir = Path(plane_dir)
    try:  # every check on the inputs, before any traces are computed
        ops = np.load(plane_dir / "ops.npy", allow_pickle=True).item()
        labels, alignment = load_cellpose_labels(seg_file), None
        if mask_image is not None:
            labels, alignment = align_to_plane(labels, mask_image, ops, settings)
        _check_plane(labels, ops, settings, plane_dir)
        registered_binaries(ops, plane_dir)
    except (ValueError, KeyError, FileNotFoundError) as error:
        raise ExtractionRefused(str(error).strip("'\"")) from error
    result = extract_traces(labels, ops, plane_dir, settings)
    write_extraction(result, ops, plane_dir, seg_file, settings, mask_image, alignment)
    log.info("Extracted %d Cellpose ROIs into %s", len(result.stat), plane_dir)
    return result

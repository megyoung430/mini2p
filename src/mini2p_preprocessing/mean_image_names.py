"""File names of the mean images saved beside a registration's ops.npy, and of the record
of the crop beside each cropped one; a module of its own so that extraction can find them
without loading the exports' plotting."""

from __future__ import annotations

from pathlib import Path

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


def crop_record_path(mask_image: Path) -> Path | None:
    """The record of the crop beside a cropped mean image, or None for any other image."""
    record_name = CROP_RECORD_OF.get(Path(mask_image).name)
    return Path(mask_image).with_name(record_name) if record_name else None

import json
import re

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from mini2p_preprocessing.batch import MANIFEST_NAME  # noqa: E402
from mini2p_preprocessing.cellpose_batch import (  # noqa: E402
    extract_all,
    write_extraction_summary,
    write_mask_alignment_pdf,
)
from mini2p_preprocessing.exports import Contrast  # noqa: E402
from mini2p_preprocessing.extraction import run_cellpose_extraction  # noqa: E402
from tests.conftest import as_contrast_png  # noqa: E402
from tests.test_rois_extraction import SETTINGS, label_image, make_plane, offset  # noqa: E402

SEG = "suite2p/plane0/meanImg_green_functional_contrast_seg.npy"
IMAGE = "suite2p/plane0/meanImg_green_functional_contrast.png"
VARIANT = "with_distortion_correction/without_destriping"


def add_segmentation(run_dir, plane, dy, dx, image=None):
    """Masks and their image from the run's own (other) registration, offset by (dy, dx)."""
    reference = run_dir / "suite2p" / "plane0"
    reference.mkdir(parents=True)
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    picture = offset(ops["meanImg"], dy, dx) if image is None else image
    as_contrast_png(picture, run_dir / IMAGE)
    np.save(run_dir / SEG, {"masks": offset(label_image(), dy, dx)}, allow_pickle=True)


@pytest.fixture
def derivatives(tmp_path, rng):
    funcimg = tmp_path / "der" / "ses-001_date-x" / "funcimg"
    planes = {}
    for run in ("run-01", "run-02", "run-03"):
        planes[run], _ = make_plane(
            funcimg / run / VARIANT / "aligned_structural", rng, texture=True
        )
    add_segmentation(funcimg / "run-01", planes["run-01"], -2, 3)
    add_segmentation(funcimg / "run-03", planes["run-03"], 0, 0, image=rng.normal(size=(40, 56)))
    return tmp_path / "der", planes


def extract(subject_dir, overwrite=False, expected_runs=3):
    return extract_all(subject_dir, 1, 1, VARIANT, SEG, IMAGE, SETTINGS, expected_runs, overwrite)


def write_manifest(folder, source):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST_NAME).write_text(json.dumps({"source_tiff": str(source)}))


def test_each_run_reports_its_alignment_or_why_it_has_none(derivatives):
    subject_dir, planes = derivatives
    rows = {row["run"]: row for row in extract(subject_dir)}
    assert rows["run-01"]["status"] == "extracted"
    assert (rows["run-01"]["dy"], rows["run-01"]["dx"]) == (2, -3)
    assert rows["run-01"]["n_rois"] == 3 and rows["run-01"]["rank_correlation_after"] > 0.5
    assert rows["run-02"]["status"] == "no masks"
    assert rows["run-03"]["status"] == "failed" and rows["run-03"]["error"]
    assert not (planes["run-03"] / "F.npy").exists()  # a refused alignment writes nothing


def test_extraction_is_reused_unless_overwritten(derivatives):
    subject_dir, planes = derivatives
    extract(subject_dir)
    written = (planes["run-01"] / "F.npy").stat().st_mtime_ns
    again = {row["run"]: row for row in extract(subject_dir)}
    assert again["run-01"]["status"] == "existing" and again["run-01"]["dx"] == -3
    assert (planes["run-01"] / "F.npy").stat().st_mtime_ns == written
    redone = {row["run"]: row for row in extract(subject_dir, overwrite=True)}
    assert redone["run-01"]["status"] == "extracted"


def test_summary_and_review_pdf_cover_every_run(derivatives, tmp_path):
    subject_dir, _ = derivatives
    rows = extract(subject_dir)
    summary = write_extraction_summary(rows, tmp_path / "summary.json")
    assert [r["status"] for r in json.loads(summary.read_text())["runs"]] == [
        "extracted",
        "no masks",
        "failed",
    ]
    pdf = write_mask_alignment_pdf(rows, tmp_path / "masks.pdf", Contrast(), "title")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf.read_bytes())) == 3
    with pytest.raises(FileExistsError):
        write_mask_alignment_pdf(rows, pdf, Contrast(), "title")


def test_a_different_extraction_is_kept_unless_overwritten(derivatives):
    subject_dir, planes = derivatives
    plane = planes["run-01"]
    run_cellpose_extraction(plane.parents[1] / "meanImg_seg.npy", plane, SETTINGS)  # e.g. QC
    kept = {row["run"]: row for row in extract(subject_dir)}["run-01"]
    assert kept["status"] == "other extraction"
    assert json.loads((plane / "cellpose_extraction.json").read_text())["mask_image"] is None
    replaced = {row["run"]: row for row in extract(subject_dir, overwrite=True)}["run-01"]
    assert replaced["status"] == "extracted"


def test_resaved_masks_or_new_settings_are_extracted_again(derivatives):
    subject_dir, planes = derivatives
    extract(subject_dir)
    seg = planes["run-01"].parents[4] / SEG
    masks = np.load(seg, allow_pickle=True).item()["masks"]
    masks[masks == 7] = 0  # edited in the Cellpose GUI, saved under the same name
    np.save(seg, {"masks": masks}, allow_pickle=True)
    row = {r["run"]: r for r in extract(subject_dir)}["run-01"]
    assert row["status"] == "extracted" and row["n_rois"] == 2


def test_masks_from_another_recording_are_refused(derivatives, tmp_path):
    subject_dir, planes = derivatives
    run_dir = planes["run-01"].parents[4]
    write_manifest(run_dir / VARIANT, tmp_path / "71rtask_00001.tif")
    write_manifest(run_dir, tmp_path / "71rtask_00002.tif")
    row = {r["run"]: r for r in extract(subject_dir)}["run-01"]
    assert row["status"] == "failed" and "71rtask_00002.tif" in row["error"]
    assert not (planes["run-01"] / "F.npy").exists()
    write_manifest(run_dir, tmp_path / "71rtask_00001.tif")
    row = {r["run"]: r for r in extract(subject_dir)}["run-01"]
    assert row["status"] == "extracted" and row["source_check"] == "same TIFF"
    assert {r["run"]: r for r in extract(subject_dir)}["run-03"]["source_check"] == "unverified"


def test_a_plane_without_a_mean_image_fails_alone(derivatives):
    subject_dir, planes = derivatives
    ops = np.load(planes["run-01"] / "ops.npy", allow_pickle=True).item()
    del ops["meanImg"]
    np.save(planes["run-01"] / "ops.npy", ops, allow_pickle=True)
    rows = {r["run"]: r for r in extract(subject_dir)}
    assert rows["run-01"]["status"] == "failed" and "meanImg" in rows["run-01"]["error"]
    assert rows["run-03"]["status"] == "failed"  # the loop carried on


def test_unexpected_errors_are_not_reported_as_refusals(derivatives, monkeypatch):
    from mini2p_preprocessing import extraction

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(extraction, "extract_traces", broken)
    with pytest.raises(RuntimeError, match="out of memory"):
        extract(derivatives[0])


def test_run_count_and_variant_are_checked(derivatives):
    subject_dir, _ = derivatives
    with pytest.raises(RuntimeError, match="Expected 4 runs"):
        extract(subject_dir, expected_runs=4)
    with pytest.raises(ValueError, match="variant"):
        extract_all(subject_dir, 1, 1, "", SEG, IMAGE, SETTINGS, 3)


def test_review_pdf_needs_rows(tmp_path):
    with pytest.raises(ValueError, match="No runs"):
        write_mask_alignment_pdf([], tmp_path / "m.pdf", Contrast(), "t")


def test_review_page_survives_masks_deleted_after_extraction(derivatives, tmp_path):
    subject_dir, planes = derivatives
    rows = extract(subject_dir)  # rows from before the masks were deleted
    (planes["run-01"].parents[4] / SEG).unlink()
    pdf = write_mask_alignment_pdf(rows, tmp_path / "m.pdf", Contrast(), "t")
    assert pdf.is_file()


def test_a_plane_without_a_settings_record_is_extracted_but_reported_without_qc(derivatives):
    subject_dir, _ = derivatives
    rows = extract_all(subject_dir, 1, 1, VARIANT, SEG, IMAGE, SETTINGS, 3,
                       qc_contrast=Contrast(1, 99.8, 1.0))  # fmt: skip
    extracted = [r for r in rows if r["status"] == "extracted"]
    assert extracted
    assert all(r["fluorescence_qc"].startswith("not saved:") for r in extracted)
    assert all("fluorescence_qc" not in r for r in rows if r["status"] != "extracted")


def batch_config(tmp_path, subject_dir, expected_runs=3):
    """A pipeline TOML naming the fixture's runs and masks, as a mouse's config does."""
    config = tmp_path / "pipeline.toml"
    config.write_text(
        '[distortion]\nmode = "off"\n'
        f'[exports]\nsubject_dir = "{subject_dir}"\nsession_first = 1\nsession_last = 1\n'
        f'expected_runs = {expected_runs}\nrun_subdir = "{VARIANT}"\n'
        f'[batch]\nraw_subject_dir = "{tmp_path / "raw"}"\n'
        f'derivatives_subject_dir = "{subject_dir}"\nsession_first = 1\nsession_last = 1\n'
        f'source_substring = ""\nsave_qc = false\ncellpose_seg = "{SEG}"\n'
        f'cellpose_image = "{IMAGE}"\n'
    )
    return config


def test_the_dry_run_lists_which_runs_have_masks_and_extracts_nothing(derivatives, tmp_path,
                                                                     capsys):  # fmt: skip
    from mini2p_preprocessing.cli import extract_batch_main

    subject_dir, planes = derivatives
    extract_batch_main(["--config", str(batch_config(tmp_path, subject_dir)), "--dry-run"])
    out = capsys.readouterr().out
    assert "2 of 3 runs have masks" in out
    assert re.search(r"ses-1 run-02: no masks .*run-02/" + re.escape(SEG), out)
    assert not any((plane / "F.npy").exists() for plane in planes.values())
    assert not list(subject_dir.glob("cellpose_extraction_summary_*.json"))


def test_the_batch_command_extracts_reports_and_fails_loudly_on_a_refused_run(
    derivatives, tmp_path, capsys
):
    from mini2p_preprocessing.cli import extract_batch_main

    subject_dir, planes = derivatives
    with pytest.raises(SystemExit, match="1 run\\(s\\) failed"):
        extract_batch_main(["--config", str(batch_config(tmp_path, subject_dir))])
    out = capsys.readouterr().out
    assert (planes["run-01"] / "F.npy").is_file() and not (planes["run-03"] / "F.npy").exists()
    assert "2 run(s) NEED ATTENTION" in out and "ses-1 run-02: no masks" in out
    summary = next(subject_dir.glob("cellpose_extraction_summary_*.json"))
    assert json.loads(summary.read_text())["counts"] == {"extracted": 1, "failed": 1,
                                                          "no masks": 1}  # fmt: skip
    assert next(subject_dir.glob("mask_alignment_*.pdf")).stat().st_size > 0


def test_the_batch_command_checks_the_run_count_before_extracting(derivatives, tmp_path,
                                                                 capsys):  # fmt: skip
    from mini2p_preprocessing.cli import extract_batch_main

    subject_dir, planes = derivatives
    with pytest.raises(SystemExit) as stop:
        extract_batch_main(["--config", str(batch_config(tmp_path, subject_dir, 4))])
    assert stop.value.code == 2 and "Expected 4 runs but found 3" in capsys.readouterr().err
    assert not any((plane / "F.npy").exists() for plane in planes.values())


def test_the_config_extraction_matches_extract_all(derivatives, tmp_path):
    from mini2p_preprocessing.cellpose_batch import extract_from_config

    subject_dir, _ = derivatives
    result = extract_from_config(batch_config(tmp_path, subject_dir))
    assert [r["status"] for r in result.rows] == ["extracted", "no masks", "failed"]
    again = extract(subject_dir)  # what the notebook's cell did by hand
    assert [r["status"] for r in again] == ["existing", "no masks", "failed"]

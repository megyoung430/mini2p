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


def batch_config(tmp_path, subject_dir, expected_runs=3, extra=""):
    """A pipeline TOML naming the fixture's runs and masks, as a mouse's config does."""
    config = tmp_path / "pipeline.toml"
    config.write_text(
        f'[distortion]\nmode = "off"\n{extra}'
        f'[exports]\nsubject_dir = "{subject_dir}"\nsession_first = 1\nsession_last = 1\n'
        f'expected_runs = {expected_runs}\nrun_subdir = "{VARIANT}"\n'
        f'[batch]\nraw_subject_dir = "{tmp_path / "raw"}"\n'
        f'derivatives_subject_dir = "{subject_dir}"\nsession_first = 1\nsession_last = 1\n'
        f'source_substring = ""\nsave_qc = false\ncellpose_seg = "{SEG}"\n'
        f'cellpose_image = "{IMAGE}"\n'
    )
    return config


def run_command(*args):
    from mini2p_preprocessing.cli import extract_batch_main

    extract_batch_main([*map(str, args)])


def nothing_written(subject_dir, planes):
    return not any((plane / "F.npy").exists() for plane in planes.values()) and not list(
        subject_dir.glob("cellpose_extraction_summary_*.json")
    )


def test_the_dry_run_lists_which_runs_have_masks_and_extracts_nothing(derivatives, tmp_path,
                                                                     capsys):  # fmt: skip
    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / IMAGE).unlink()
    run_command("--config", batch_config(tmp_path, subject_dir), "--dry-run")
    out = capsys.readouterr().out
    assert "2 of 3 runs have masks" in out
    assert re.search(r"ses-1 run-01: masks .*run-01/" + re.escape(SEG), out)
    assert "ses-1 run-02: no masks" in out
    assert "ses-1 run-03: masks, but no mask image (will fail)" in out
    assert nothing_written(subject_dir, planes)


def test_a_run_with_masks_that_fails_makes_the_command_fail_after_reporting(
    derivatives, tmp_path, capsys
):
    subject_dir, planes = derivatives
    with pytest.raises(SystemExit, match="1 run\\(s\\) with masks got no traces"):
        run_command("--config", batch_config(tmp_path, subject_dir))
    out = capsys.readouterr().out
    assert (planes["run-01"] / "F.npy").is_file() and not (planes["run-03"] / "F.npy").exists()
    assert "2 run(s) NEED ATTENTION" in out and "ses-1 run-02: no masks" in out
    assert "Masks not checked against the run's TIFF: ses-1 run-01, ses-1 run-03" in out
    summary = next(subject_dir.glob("cellpose_extraction_summary_*.json"))
    counts = json.loads(summary.read_text())["counts"]
    assert counts == {"extracted": 1, "failed": 1, "no masks": 1}
    assert next(subject_dir.glob("mask_alignment_*.pdf")).stat().st_size > 0


def test_runs_without_masks_alone_do_not_fail_the_command(derivatives, tmp_path, capsys):
    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / SEG).unlink()  # not segmented yet
    run_command("--config", batch_config(tmp_path, subject_dir))
    assert "1 of 3 runs have masks" in capsys.readouterr().out
    assert (planes["run-01"] / "F.npy").is_file()


def test_an_unfinished_batch_run_with_masks_fails_the_command(derivatives, tmp_path):
    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / SEG).unlink()
    variant_dir = planes["run-01"].parents[4] / VARIANT
    (variant_dir / MANIFEST_NAME).write_text(json.dumps({"source_tiff": "x.tif",
                                                         "status": "running"}))  # fmt: skip
    with pytest.raises(SystemExit, match="1 run\\(s\\) with masks got no traces"):
        run_command("--config", batch_config(tmp_path, subject_dir))


def test_an_unfinished_batch_run_without_masks_does_not_fail_the_command(derivatives, tmp_path,
                                                                         capsys):  # fmt: skip
    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / SEG).unlink()
    variant_dir = planes["run-02"].parents[4] / VARIANT  # run-02 has no masks
    (variant_dir / MANIFEST_NAME).write_text(json.dumps({"source_tiff": "x.tif",
                                                         "status": "running"}))  # fmt: skip
    run_command("--config", batch_config(tmp_path, subject_dir), "--dry-run")
    assert "ses-1 run-02: no masks, but batch run running (skipped)" in capsys.readouterr().out
    run_command("--config", batch_config(tmp_path, subject_dir))
    assert "ses-1 run-02: incomplete run" in capsys.readouterr().out


def test_a_config_without_exports_is_refused(tmp_path, capsys):
    config = tmp_path / "pipeline.toml"
    config.write_text('[distortion]\nmode = "off"\n')
    with pytest.raises(SystemExit) as stop:
        run_command("--config", config)
    assert stop.value.code == 2 and "has no [exports] table" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_runs": 4}, "Expected 4 runs but found 3"),
        ({"extra": "[fluorescence]\nnot_a_setting = 1\n"}, "not_a_setting"),
    ],
)
def test_a_wrong_config_is_refused_before_anything_even_in_a_dry_run(
    derivatives, tmp_path, capsys, change, message
):
    subject_dir, planes = derivatives
    for extra_args in ([], ["--dry-run"]):
        with pytest.raises(SystemExit) as stop:
            run_command("--config", batch_config(tmp_path, subject_dir, **change), *extra_args)
        assert stop.value.code == 2 and message in capsys.readouterr().err
    assert nothing_written(subject_dir, planes)


def test_no_run_with_masks_is_refused_before_writing_anything(derivatives, tmp_path, capsys):
    subject_dir, planes = derivatives
    config = batch_config(tmp_path, subject_dir)
    config.write_text(config.read_text().replace(SEG, "suite2p/plane0/typo_seg.npy"))
    with pytest.raises(SystemExit) as stop:
        run_command("--config", config)
    assert stop.value.code == 2 and "has masks at run-XX/suite2p" in capsys.readouterr().err
    assert nothing_written(subject_dir, planes)


def test_the_config_request_extracts_what_extract_all_does(derivatives, tmp_path):
    from mini2p_preprocessing.cellpose_batch import extract_request, load_request

    subject_dir, _ = derivatives
    by_config = extract_request(load_request(batch_config(tmp_path, subject_dir)), overwrite=True)
    by_hand = extract(subject_dir, overwrite=True)  # what the notebook's cell did before
    fields = ("run", "status", "dy", "dx", "n_rois", "source_check")
    assert [[r[f] for f in fields] for r in by_config] == [[r[f] for f in fields] for r in by_hand]


# ---- masks drawn on the cropped mean image -----------------------------------------
CROPPED_SEG = "suite2p/plane0/meanImg_cropped_green_functional_contrast_seg.npy"
CROPPED_IMAGE = "suite2p/plane0/meanImg_cropped_green_functional_contrast.png"
CROP = {"rows": [3, 37], "columns": [4, 51], "full_shape": [40, 56]}


def add_cropped_segmentation(run_dir, plane, dy, dx, record=True):
    """Masks drawn on the run's other registration's mean image cropped as the exports crop
    it (CROP), with the crop record the exports write beside it."""
    (run_dir / "suite2p" / "plane0").mkdir(parents=True, exist_ok=True)
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    (r0, r1), (c0, c1) = CROP["rows"], CROP["columns"]
    as_contrast_png(offset(ops["meanImg"], dy, dx)[r0:r1, c0:c1], run_dir / CROPPED_IMAGE)
    labels = offset(label_image(), dy, dx)[r0:r1, c0:c1]
    np.save(run_dir / CROPPED_SEG, {"masks": labels}, allow_pickle=True)
    if record:
        (run_dir / CROPPED_IMAGE).with_name("meanImg_cropped_fixed_contrast_settings.json"
                                            ).write_text(json.dumps(CROP))  # fmt: skip


def default_masks_config(tmp_path, subject_dir):
    """A config that leaves [batch] cellpose_seg and cellpose_image at their defaults."""
    config = batch_config(tmp_path, subject_dir)
    text = re.sub(r"cellpose_(seg|image) = .*\n", "", config.read_text())
    config.write_text(text)
    return config


def test_masks_drawn_on_the_cropped_image_are_extracted_in_the_full_frame(derivatives, tmp_path,
                                                                        capsys):  # fmt: skip
    from mini2p_preprocessing.plane import load_plane_traces

    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / SEG).unlink()
    add_cropped_segmentation(planes["run-02"].parents[4], planes["run-02"], -2, 3)
    config = default_masks_config(tmp_path, subject_dir)
    run_command("--config", config, "--dry-run")
    assert re.search(r"ses-1 run-02: masks .*" + re.escape(CROPPED_SEG), capsys.readouterr().out)
    run_command("--config", config)
    summary = json.loads(next(subject_dir.glob("cellpose_extraction_summary_*.json")).read_text())
    row = {r["run"]: r for r in summary["runs"]}["run-02"]
    assert row["status"] == "extracted" and (row["dy"], row["dx"]) == (2, -3)
    assert row["seg_file"].endswith(CROPPED_SEG)
    # back on the cells of the plane, exactly where uncropped masks would put them
    extracted = load_plane_traces(planes["run-02"]).labels  # numbered 1..n by the extraction
    np.testing.assert_array_equal(extracted > 0, label_image() > 0)
    assert len(np.unique(extracted[extracted > 0])) == 3
    record = json.loads((planes["run-02"] / "cellpose_extraction.json").read_text())
    assert record["mask_alignment"]["drawn_on_crop"] == {"rows": [3, 37], "columns": [4, 51]}
    assert next(subject_dir.glob("mask_alignment_*.pdf")).stat().st_size > 0


def test_a_run_with_both_kinds_of_masks_is_refused(derivatives, tmp_path, capsys):
    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / SEG).unlink()
    add_cropped_segmentation(planes["run-01"].parents[4], planes["run-01"], -2, 3)
    config = default_masks_config(tmp_path, subject_dir)
    run_command("--config", config, "--dry-run")
    assert (
        f"ses-1 run-01: masks in more than one of {SEG}, {CROPPED_SEG}" in capsys.readouterr().out
    )
    with pytest.raises(SystemExit, match="1 run\\(s\\) with masks got no traces"):
        run_command("--config", config)
    assert not (planes["run-01"] / "F.npy").exists()


def test_cropped_masks_without_their_crop_record_are_refused(derivatives, tmp_path, capsys):
    subject_dir, planes = derivatives
    add_cropped_segmentation(planes["run-02"].parents[4], planes["run-02"], 0, 0, record=False)
    with pytest.raises(SystemExit):
        run_command("--config", default_masks_config(tmp_path, subject_dir))
    assert "crop record" in capsys.readouterr().out
    assert not (planes["run-02"] / "F.npy").exists()


def test_mask_alternatives_must_be_paired():
    from mini2p_preprocessing.batch import BatchSettings

    with pytest.raises(ValueError, match="paired by position"):
        BatchSettings(raw_subject_dir="/r", derivatives_subject_dir="/d", session_first=1,
                      session_last=1, source_substring="", cellpose_seg=["a", "b"],
                      cellpose_image="c")  # fmt: skip


def test_uncrop_refuses_masks_that_are_not_the_crop_s_size():
    from mini2p_preprocessing.extraction import CropRecord, uncrop

    with pytest.raises(ValueError, match="not the size of their crop"):
        uncrop(np.zeros((5, 5), np.int32), np.zeros((5, 5)), CropRecord(**CROP))


@pytest.mark.parametrize("record", [{"columns": [4, 51], "full_shape": [40, 56]},
                                    {**CROP, "rows": [3, 41]}, "not json"])  # fmt: skip
def test_a_malformed_crop_record_refuses_the_run_and_the_review_pdf_is_still_written(
    derivatives, tmp_path, capsys, record
):
    subject_dir, planes = derivatives
    run_dir = planes["run-02"].parents[4]
    add_cropped_segmentation(run_dir, planes["run-02"], 0, 0)
    text = record if isinstance(record, str) else json.dumps(record)
    (run_dir / CROPPED_IMAGE).with_name("meanImg_cropped_fixed_contrast_settings.json").write_text(
        text
    )
    with pytest.raises(SystemExit):
        run_command("--config", default_masks_config(tmp_path, subject_dir))
    assert "is not a crop record" in capsys.readouterr().out
    assert next(subject_dir.glob("mask_alignment_*.pdf")).stat().st_size > 0


def test_a_run_already_extracted_from_one_of_two_mask_sets_is_kept(derivatives, tmp_path):
    subject_dir, planes = derivatives
    (planes["run-03"].parents[4] / SEG).unlink()
    config = default_masks_config(tmp_path, subject_dir)
    run_command("--config", config)  # run-01 extracted from its whole-image masks
    add_cropped_segmentation(planes["run-01"].parents[4], planes["run-01"], -2, 3)
    run_command("--config", config)  # not refused: its extraction is current
    summary = json.loads(next(subject_dir.glob("cellpose_extraction_summary_*.json")).read_text())
    assert {r["run"]: r["status"] for r in summary["runs"]}["run-01"] == "existing"
    with pytest.raises(SystemExit, match="got no traces"):  # but replacing it is ambiguous
        run_command("--config", config, "--overwrite")


def test_setting_only_the_seg_file_keeps_the_whole_image_as_its_image():
    from mini2p_preprocessing.batch import BatchSettings

    settings = BatchSettings(
        raw_subject_dir="/r", derivatives_subject_dir="/d", session_first=1, session_last=1,
        source_substring="", cellpose_seg="my_seg.npy",
    )  # fmt: skip
    assert settings.cellpose_masks == [("my_seg.npy", IMAGE)]


def test_the_qc_notebook_s_cropped_image_uses_its_own_crop_record(tmp_path):
    from mini2p_preprocessing.extraction import load_crop_record

    image = tmp_path / "meanImg_cropped_green_contrast.png"
    (tmp_path / "meanImg_cropped.json").write_text(json.dumps(CROP))
    assert load_crop_record(image).rows == (3, 37)
    assert load_crop_record(tmp_path / "meanImg_green_functional_contrast.png") is None


def test_a_wide_crop_border_does_not_lower_the_alignment_scores(rng):
    """Scored on the crop alone, cropped masks match as well as whole-image ones do."""
    from mini2p_preprocessing.alignment import align_labels
    from mini2p_preprocessing.extraction import CropRecord, uncrop
    from tests.conftest import textured_image

    plane = textured_image(rng, shape=(160, 160)) + rng.normal(0, 0.6, (160, 160))
    drawn_on = offset(plane, -2, 3) + rng.normal(0, 0.6, (160, 160))
    labels = np.zeros((160, 160), np.int32)
    labels[60:66, 60:66] = 1
    labels = offset(labels, -2, 3)
    limits = dict(max_shift_px=10, tolerance_px=2, min_correlation=0.3, min_retained_fraction=0.5,
                  background_sigma_px=12.0)  # fmt: skip
    _, whole = align_labels(labels, drawn_on, plane, **limits)
    crop = CropRecord(rows=(30, 154), columns=(25, 150), full_shape=(160, 160))  # wide margins
    region = (slice(*crop.rows), slice(*crop.columns))
    masks = uncrop(labels[region], drawn_on[region], crop)
    _, cropped = align_labels(masks.labels, masks.image, plane, mask_valid=masks.covered, **limits)
    assert (cropped["dy"], cropped["dx"]) == (whole["dy"], whole["dx"]) == (2, -3)
    assert cropped["rank_correlation_after"] > whole["rank_correlation_after"] - 0.05
    assert min(cropped["quadrant_fits"]) > min(whole["quadrant_fits"]) - 0.05
    _, flat_border = align_labels(masks.labels, masks.image, plane, **limits)  # scored everywhere
    assert flat_border["rank_correlation_after"] < cropped["rank_correlation_after"] - 0.1


def cell_scene(seed, size=256, margin=40):
    """Gaussian blobs on smooth background, larger than the view so it can be moved."""
    from scipy.ndimage import gaussian_filter

    r = np.random.default_rng(seed)
    side = size + 2 * margin
    yy, xx = np.mgrid[:side, :side]
    image = np.zeros((side, side))
    for _ in range(250):
        cy, cx = r.uniform(5, side - 5, 2)
        image += r.uniform(0.5, 2) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18)
    return image + 0.5 * gaussian_filter(r.normal(0, 1, image.shape), 8)


def test_a_small_crop_s_edge_does_not_pull_the_shift():
    """The shift is found from the covered pixels alone, tapered at the crop's own edges:
    with the crop's edge in the search, or tapered at the frame's edges, these crops came out
    a pixel off and were accepted."""
    from mini2p_preprocessing.alignment import best_shift
    from mini2p_preprocessing.extraction import CropRecord, uncrop

    rng = np.random.default_rng(0)
    scene, size, m = cell_scene(0), 256, 40
    yy, xx = np.mgrid[:size, :size]
    vignette = np.exp(-(((yy - size / 2) / size) ** 2 + ((xx - size / 2) / size) ** 2) * 3)

    def view(oy, ox):
        return scene[m + oy : m + oy + size, m + ox : m + ox + size] * vignette + rng.normal(
            0, 0.04, (size, size)
        )

    plane = view(0, 0)
    crop = CropRecord(rows=(150, 251), columns=(5, 251), full_shape=(size, size))
    region = (slice(*crop.rows), slice(*crop.columns))
    for shift in ((-3, 2), (3, -2), (2, 5)):
        drawn_on = view(*shift)[region]
        lo, hi = np.percentile(drawn_on, [1, 99.5])
        shown = np.clip((drawn_on - lo) / (hi - lo), 0, 1)  # as the contrast PNG holds it
        masks = uncrop(np.zeros(crop.shape, np.int32), shown, crop)
        assert best_shift(plane, masks.image, 24.0, masks.covered) == shift


def test_a_quadrant_mostly_outside_the_crop_has_no_structure():
    from mini2p_preprocessing.alignment import QUADRANT_MIN_COVERED, _structure

    detail = np.random.default_rng(0).normal(size=(40, 40))
    assert _structure(detail) > 0
    mostly_outside = detail.copy()
    mostly_outside[: int(40 * (1 - QUADRANT_MIN_COVERED / 2))] = np.nan
    assert _structure(mostly_outside) == 0.0
    half = detail.copy()
    half[:20] = np.nan
    assert _structure(half) > 0


def test_the_raw_crop_tiffs_count_as_cropped_images():
    from mini2p_preprocessing.mean_image_names import CROP_RECORD_OF

    assert CROP_RECORD_OF["meanImg_cropped_green_functional_raw.tif"] == (
        "meanImg_cropped_fixed_contrast_settings.json"
    )
    assert CROP_RECORD_OF["meanImg_cropped_green_raw.tif"] == "meanImg_cropped.json"

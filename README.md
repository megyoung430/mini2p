# mini2p-preprocessing

Scan-phase (bidiphase) correction, optional destriping, distortion correction and
Suite2p registration for two-channel Mini2P recordings, plus batch processing and
mean-image review exports.

Every setting, its default, and what to rerun after changing it: [`docs/settings.md`](docs/settings.md).

Every file and function, with the processing steps and the output folders drawn out:
the [code map](https://megyoung430.github.io/mini2p/) (see [Code map](#code-map)).

## Setup

```bash
uv sync                      # reproducible environment from uv.lock
uv sync --extra notebook     # adds JupyterLab and ipywidgets for the QC notebook
cp config/pipeline.example.toml config/pipeline.toml   # git-ignored; fill in your paths
uv run pytest                # synthetic-data tests, no lab data needed
```

Wherever you use the notebooks, update with `uv sync --extra notebook` every time: a plain
`uv sync` removes the extra's packages, JupyterLab included (a running JupyterLab then cannot
start kernels).

`config/pipeline.toml` holds every setting and machine path. The notebooks, the
CLI and the batch workers all read it, so they cannot drift apart.

## Running

- **One recording, interactively:** `notebooks/qc_single_run.ipynb`. Previews the
  per-frame phase (or, with `method = "chunked"`, the phase trace and a manual-offset
  slider), writes each stage and shows QC figures for each.
- **One recording, headless:**
  `uv run mini2p-preprocess --config config/pipeline.toml --input RAW.tif --output-dir RUN_DIR/with_distortion_correction/without_destriping`
  (or `.../with_destriping` with `[destripe] enabled = true`; a folder that disagrees
  with the settings is refused)
- **Many sessions:** `notebooks/batch_and_exports.ipynb`. Builds a dry-run plan,
  launches one CLI process per pending TIFF, then exports mean images and PDFs.
- **Many sessions on the cluster, one job per TIFF:** `mini2p-batch prepare`, then
  `sbatch --array` (see [Batch as a SLURM array](#batch-as-a-slurm-array)).
- **Sessions the batch has finished, while it runs:** `notebooks/post_batch_sessions.ipynb`,
  in a second kernel. Exports, Cellpose extraction and an alignment review for the chosen
  sessions, only for runs the batch completed since `rerun_completed_before`.
- **Which correction before ΔF/F0, for one run:** `notebooks/extraction_comparison.ipynb`,
  after the QC notebook has registered and extracted the run. Compares, on the same ROIs,
  the fixed neuropil correction, a per-ROI fitted coefficient, no neuropil subtraction, and
  background regression (vessel or non-ROI) with and without neuropil subtraction (for
  soma-targeted indicators, whose neuropil holds little indicator), with two diagnostics:
  how far ROIs stand above their neuropil, and whether the field-wide fluctuation moves green
  and red by the same fraction (hardware) or green more (blood volume, indicator signal).

### Raw mean previews: is a recording worth preprocessing?

`mini2p-raw-means` plots the mean of the first frames of each channel of every raw TIFF of
one or more subjects, read straight from the acquired TIFFs before any preprocessing:

```bash
uv run mini2p-raw-means --config config/pipeline.toml --frames 500 --subject-dir \
    /Volumes/behrens/meg/3x3_field_magnitude_bandit/rawdata/cohort-01/sub-03_id-MY_71_R \
    /Volumes/behrens/meg/3x3_field_magnitude_bandit/rawdata/cohort-01/sub-05_id-MY_72_L
```

- **Where the figures go:** every `ses-*/funcimg/*.tif` gets
  `<tiff stem>_raw_meanImg_first500.{png,pdf,svg}` with a caption, titled by the TIFF's
  name, in `derivatives/<cohort>/<subject>/<session>/funcimg/preview-all-tifs/`. That
  folder holds only previews, so nothing in the run folders is touched. The derivatives
  folder is the raw folder with `rawdata` replaced by `derivatives`; give it with
  `--derivatives-subject-dir` otherwise.
- **Nothing is redone:** a TIFF whose preview is already in that folder (a caption naming
  it, with its file size and frame count, and the figure files) is not read again; a TIFF
  whose size has changed since is previewed again.
- **To flip through:** each subject gets `preview-all-tifs_raw_meanImg_first500.pdf`, one
  page per TIFF in session order and, within a session, in order of acquisition start
  (ScanImage's `epoch` in the TIFF header, or the file time for a TIFF without one, with a
  warning), and `raw_mean_previews_first500.json`, a summary of every TIFF; both in the
  derivatives subject folder.
- **Failures:** a TIFF that cannot be read is reported (the command then exits with
  status 1) and the others still go ahead.

Only the first frames of each TIFF are read: about 0.5 GB per 512 x 512, 2-channel TIFF for
500 frames, so many TIFFs on a network share take a while; on the cluster, run it next to
the data. The QC notebook's first section shows the same figure for its one recording, in
its `quality_control/raw_mean/` folder.

### A recording stopped mid-frame

A recording stopped in the middle of a frame can end with only that frame's first
channel(s) saved, so its page count is not a multiple of the channel count. The unfinished
last frame is then left out, with a warning, when ScanImage's frame numbers in the page
headers are in step with the page positions (counted from the first page) and the leftover
pages are the next frame. Otherwise the TIFF is refused: a page lost earlier would swap the
channels of every later frame, and a gap in the numbering means frames were lost. These
headers are checked only when the page count is not a multiple of the channel count.

### With and without destriping

Each variant has its own subfolder of `run-XX/`: `with_distortion_correction/` or
`without_distortion_correction/` (from `[distortion] mode`), then `without_destriping/`
or `with_destriping/`. The batch picks destriping from `[batch] destripe`, the QC
notebook and the CLI from `[destripe] enabled` (the CLI's `--destripe` overrides it).
Suite2p's output goes one level further down, in a folder named for the channel it
aligned on, so registrations aligned on either channel never share a folder; the
corrected TIFFs do not depend on that channel and stay in the variant folder:

```
run-01/
  with_distortion_correction/
    with_destriping/                  corrected TIFFs and their sidecars
      aligned_structural/
        suite2p/                      [registration] save_folder
          plane0/                     Suite2p's results and binaries
          motion_alignment.json       which channel, and why
          movies/
        suite2p_rigid_sigma3/         another registration (another save_folder)
          plane0/                     its results and binaries
          motion_alignment.json
          movies/
      aligned_functional/
        suite2p/plane0/
    without_destriping/
  without_distortion_correction/
    with_destriping/
    without_destriping/
```

`[registration] motion_alignment_source = "auto"` (the default) aligns each run on the
structural channel when the per-frame bidiphase step trusted it for at least
`auto_structural_min_fraction` of frames, and on the functional channel otherwise, so
the folder is the one it chose. Wherever a variant is named (`[exports] run_subdir`,
`[movies] variant`) it is written `with_distortion_correction/with_destriping`; in file
names (export summaries, PDFs, movies) the `/` becomes `_`. `[exports] alignment` and
`[movies] alignment` pick the registration: `"auto"` takes the one `aligned_*` folder a
run has and refuses a run that has both. Registering on one channel removes the other
channel's `aligned_*/` folder if it registered a different or since-rewritten TIFF (it is
stale; same guards as re-registering), and keeps it if it registered the same TIFF, so
the two can be compared. "Same TIFF" means the same file name, size and modification
time, so copy session folders with a tool that keeps file times (`rsync -a`, `cp -p`,
Finder); a plain `cp` makes the other channel's registration look stale. A variant folder in the old layout (`suite2p/` directly inside)
is flagged by the batch plan rather than skipped: move or delete it to register again.

For both variants over many sessions, run the batch once with `destripe = false` and
once with `destripe = true`, in either order. Each launch freezes its own copy of the
config, so the setting can be changed as soon as a batch has started. To export, set
`[exports] run_subdir` to the variant and run the export cells once per variant; the
summary JSON and PDFs carry the variant in their names.

`run-XX/suite2p/` itself is the registration the Cellpose masks were drawn on, and
the batch never changes it. The planner only checks that whatever is recorded
directly in `run-XX/` came from the same TIFF as the run, and flags a conflict if not.

### Batch as a SLURM array

On the cluster, run the batch as a SLURM array: one job per pending TIFF, in parallel, each
recorded in its run folder's `source_tiff.json` as in the notebook's batch.

1. **Only the TIFFs that align to behavior (optional).** In magnitude-bandit-analysis, on the
   cluster (the CSV holds paths as the batch will see them), list which of a mouse's TIFFs
   can be put on pyControl time:

   ```bash
   uv run --extra funcimg python scripts/funcimg/list_aligned_runs.py \
       <raw subject dir> <derivatives subject dir>/aligned_runs.csv
   ```

   It takes every TIFF of every numbered session, whatever its name, pairs each with its DAQ
   file by acquisition order and number of frames and the DAQ file with its behavior file by
   rsync pulses, and numbers the TIFFs that reach a behavior file `run-01`, `run-02`, ... per
   session in acquisition order. Point `[batch] aligned_runs_csv` at the CSV (and leave
   `source_substring` unset): the batch then runs only those TIFFs, each into the run folder
   the CSV gives it, says why each other TIFF is skipped, and allows gaps in the session
   range. The CSV's numbers hold only for the files that existed when it was written, so
   list the runs again after adding sessions, TIFFs, DAQ or behavior files: the plan
   refuses a CSV that does not list a session's TIFF, gives one run folder to two TIFFs,
   marks aligned a TIFF the batch cannot find, or was written by the older listing script.
   Output numbered another way before (by `source_substring`) belongs outside
   `funcimg/run-*`, e.g. in `funcimg/preprocessing-first-round/`: the plan refuses a run
   folder the CSV does not assign, a TIFF already in another run folder, and a
   `frame_times.npz` made from another TIFF.
2. **Check the plan:** `uv run mini2p-batch plan --config config/pipeline.toml`.
3. **Prepare:** `uv run mini2p-batch prepare --config config/pipeline.toml` freezes the
   config to `batch_config_<time>.toml`, writes `batch_tasks_<time>.json` beside it (one row
   per pending run), lists what it skips and why, and prints the `sbatch` line to submit.
   It refuses while this mouse's earlier array jobs are still queued or running
   (`--allow-queued` to override), since their runs would be planned again; jobs are tied to
   the mouse by the `--comment` in the printed line. The newest prepare counts as the
   launch for `post_batch_sessions.ipynb`, so if you prepare again, submit the newest list.
4. **Submit** the printed line from the repo folder, e.g.
   `mkdir -p slurm_logs && MINI2P_ENV=<env> sbatch --array=1-<N> --comment="<derivatives dir>" scripts/slurm/batch_array.sh <tasks json>`
   (`--array=1-<N>%8` runs at most 8 at once). Each job runs `mini2p-batch task` on its row
   and logs to `slurm_logs/`. Set memory, time and CPUs at the top of
   `scripts/slurm/batch_array.sh`. It uses the `cpu` partition, where jobs are not
   preempted as on `cpu_backfill`.
5. **If some jobs fail,** resubmit only those tasks (`--array=3,5`). A task skips its row if
   this launch, or a later one, already completed it, or another live job is running it. A job stopped at its
   time limit marks its run interrupted, and one killed outright (out of memory) is seen to
   have ended, so a new `prepare` retries both. Retrying a run whose folder exists needs
   `overwrite = true`.

Leave `[registration] fast_disk` unset on the cluster, or set it to a folder every node
sees: each job's binaries would otherwise be left on its node. `prepare` refuses the usual
node-private folders (`/tmp`, `/var/tmp`, `/dev/shm`, `$TMPDIR`) but cannot recognise every
local scratch disk.

**Run folders numbered differently from now.** The batch numbers a session's TIFFs `run-01`,
`run-02`, ... and refuses (a conflict in the plan) when a TIFF's output is already in another
run folder, in any variant: magnitude-bandit-analysis pairs run folders with behavior by
number alone. Output made while macOS `._*.tif` files still counted as TIFFs can be shifted
by one this way. Each conflict names the folders; move the misnumbered run folders' contents
to the run number the plan gives, or delete them and process again. One mouse per config (its own `[batch]`): prepare and submit each
separately.

### Suite2p binaries on a local disk

Suite2p writes each run's registered movie (`data.bin`, `data_chan2.bin`, about 3.4 GB each
for a 7,000-frame two-channel run) and rereads it several times while registering. Over a
network share this is slow and can fail with `OSError: [Errno 5] Input/output error`. Set
`[registration] fast_disk` to a local folder: the binaries go to
`<fast_disk>/<cohort>_<subject>_<session>_funcimg_<run>_<variant>_aligned_<channel>/` (with
`_<save_folder>` added for a `save_folder` other than `suite2p`), everything else still goes beside the run, and
`ops["reg_file"]` records where the binary is. Cellpose extraction reads the binary, so keep a
run's folder until it has been extracted. Re-registering does not clear these local folders.
Two copies of one run (e.g. on the share and on the laptop) registered with the same `fast_disk`
share a local folder, so the second overwrites the first one's binaries; the first is then
refused when loaded and must be registered again.

### Several registrations of one variant

Each `[registration] save_folder` of a variant is a registration of its own, with its own
results, binaries, `motion_alignment.json` and registration QC plots (see "QC notebook
outputs"). Suite2p always writes binaries to a `suite2p/plane0` folder, so for a `save_folder`
other than `suite2p` they are written to `<save_folder>/suite2p/plane0/` and then moved into
`<save_folder>/plane0/`, beside the results, with `ops.npy` and `db.npy` updated (with
`fast_disk` set they stay on the local disk). Registrations made between PR #36 and PR #37 keep
theirs in `<save_folder>/suite2p/plane0/`, where they are still found. Re-registering a
`save_folder` clears only that folder.

Up to and including mini2p PR #33, a registration into another `save_folder` wrote its binaries
over those of the variant's `suite2p` registration. So in any `aligned_<channel>/` folder that
has held a registration in another `save_folder`, register the `suite2p` registration again, and
the other save_folders too. Until then, a registration made by those versions whose binary was
written after its `ops.npy` stops with an error when loaded; `F.npy` or background TIFFs already
extracted from such a binary are not checked. Update mini2p everywhere that registers into the
same folders (laptop, cluster): an older version would still write a second registration's
binaries over the first one's.

### Comparing the registrations of a sweep

`mini2p-compare-registrations` measures every `<save_folder>/plane0` of one `aligned_<channel>/`
folder the same way, on the same frames and in the crop no registration's shifts wrap into,
without cell segmentation:

```bash
uv run mini2p-compare-registrations /path/to/run-02/without_distortion_correction/with_destriping/aligned_structural
```

- **Alignment** (1000 evenly spaced frames, `--frames`): frame-to-mean correlation (median
  and 5th percentile), residual subpixel shift and mean-image crispness of each channel;
  Suite2p's regDX (when it computed it) and bad frames.
- **Signal** (5 contiguous blocks of 600 frames, `--blocks`, `--block-frames`; 4 px patches,
  `--patch-px`; high-passed over 10 s, `--detrend-s`): green peak SNR (largest fluctuations
  over frame-to-frame noise), green noise level (Rupprecht et al. 2021, %/√Hz), the green
  local correlation image (each pixel against its 8 neighbours) and its contrast, red
  fluctuation (the red signal should not change, so this is motion left in it), and the
  correlation between green and red fluctuations (shared motion).
- **Putative cells** (the 71R / AB08 / M measure, `cell_snr.py`; first 4.3 min,
  `--cell-minutes`, 0 for the whole recording): the 200 strongest cell-scale peaks of Suite2p's
  green mean image (`--cells`; geometry for a 512 px scan, `--scan-px`), each a disc-minus-
  annulus trace in 0.5 s bins. Green resting SNR (how far cells sit above their surroundings,
  over noise), large transients per minute (rising crossings of 4.5 SD after a 16 s
  high-pass), the same on flipped traces (the noise count), cells with at least one, and the
  count in red at the same places, which should be at the noise count (above it = motion).
- **Segmented cells instead**: put a Cellpose `*_seg.npy` and the image its masks were drawn
  on (same name, `.png` or `.tif`) in a `cell_segmentation/` folder at or above the aligned
  folder within its run, e.g. `run-02/preprocessing_sweep/cell_segmentation/` (the nearest
  such folder is used, none above `run-XX/`, and files named `*vessel*` or `*background*` are
  ignored), or pass `--seg` (and `--mask-image`). The
  masks are shifted onto each registration's own mean image, since each registration aligns
  to its own reference (the shift is in the table as `mask_dy`, `mask_dx`; pass `--config` to
  align with your `[fluorescence]` mask limits and cell diameter). Every registration is
  measured on the same masks: those every registration keeps, each with room for its ring
  inside the crop; the caption counts the rest. Masks that one shift cannot align stop the
  comparison before anything is measured. Each cell's trace is its mask minus a ring around
  it outside every mask; the measures are the same. `--putative-cells` ignores a segmentation.

Red is the fairer test of motion. Motion left in a movie also raises green peak SNR, local
correlation and transient counts, so compare the green measures only among registrations the
red measures find equally well aligned. Nonrigid registration interpolates each frame by its
own subpixel shifts, while rigid registration moves frames by whole pixels; interpolation
alone changes every measure that depends on pixel noise (fluctuation, noise level, local
correlation, crispness, frame-to-mean r, resting SNR), in either direction. So compare those
within one mode (e.g. smooth_sigma or norm_frames among rigid registrations), and between
rigid and nonrigid rely on residual shift and on transient counts against the flipped and red
counts. Local correlation compares only between rigid registrations: under nonrigid
registration the interpolation varies across Suite2p's block grid, which changes with the
settings. Suite2p computes regDX with each registration's own smooth_sigma. The alignment and
signal measures use the crop no compared registration wraps into, so numbers compare within
one comparison only. The table, the measures figure and the images (red and green mean of
each registration) are saved in `<aligned folder>/registration_comparison/`; `--overwrite`
replaces an earlier comparison. It reads the registrations only; on a cluster node it takes a
few minutes per registration.

### Re-running, extraction and outputs

`[batch] rerun_completed_before = <time>` registers again every run that finished
before that time, e.g. `2026-10-21T09:00:00+01:00` (a time zone is required). Keep the
same time when relaunching after a failure, so runs the rerun already replaced are
skipped. Each run's `suite2p/` folder is cleared first, because Suite2p would otherwise
reuse the old binary and skip registration. Clearing needs `overwrite = true` (checked
at launch), happens only inside `<variant>/aligned_<channel>/`, and is refused if the
folder holds any `*_seg.npy`.

After a batch, the last cells of the batch notebook (run once per variant, with
`[exports] run_subdir` set to it):

1. **Contrast exports:** green and red mean images per run, as raw TIFFs and as
   contrast PNGs with a red/green overlay, using the `[exports]` contrast; and the same
   cropped to the region no frame's registration shifts wrap into
   (`meanImg_cropped_green_functional_contrast.png`, `..._red_structural_...`, raw TIFFs and
   `meanImg_cropped_fixed_contrast_settings.json`; the contrast taken over the cropped
   image). They are named apart from the QC notebook's hand-tuned `meanImg_cropped_*` files,
   which they never replace. A run whose shifts leave no region is reported and not cropped.
2. **Review PDFs** of those mean images across runs.

Steps 1 and 2 also run without the notebook, e.g. on the cluster after an array batch:
`uv run mini2p-export-means --config config/pipeline.toml [--pdf meanImg_aligned_runs.pdf]
[--high-resolution]`. It needs exactly `[exports] expected_runs` registered runs of
`run_subdir` in the session range, and keeps existing files unless `overwrite` /
`pdf_overwrite`.
3. **Cellpose extraction:** `run-XX/<cellpose_seg>`, drawn on `run-XX/<cellpose_image>`,
   is aligned onto the variant's mean image (each may list alternatives paired by position,
   and each run uses the one it has; by default masks drawn on the whole mean image or on
   its crop, `meanImg_cropped_green_functional_contrast*`, which are put back in the full
   frame from the crop record beside the image and matched on the crop alone; a run with
   both fails unless already extracted from one of them) and extracted into its `suite2p/plane0`
   (`stat`, `F`, `Fneu`, `iscell`, `spks`, red traces, `cellpose_extraction.json`).
   Nothing is written for a run whose alignment is refused or whose masks' registration
   is of a different TIFF (`failed`). An extraction from the same masks and settings is
   kept; one from other masks is kept unless `EXTRACT_OVERWRITE`.
4. **Alignment review:** `cellpose_extraction_summary_<label>.json` and
   `mask_alignment_<label>.pdf`, one page per run with the masks as segmented and as
   shifted onto the variant's mean image.

Steps 3 and 4 also run without the notebook: `uv run mini2p-extract-batch --config
config/pipeline.toml` (`--dry-run` only lists which runs have masks; `--overwrite` as
`EXTRACT_OVERWRITE`). It checks the whole config and needs `[exports] expected_runs`
registered runs before doing anything, extracts every run whose `run-XX/<cellpose_seg>`
exists, and keeps runs already extracted from the same masks. It exits with an error if no
run has masks (before writing anything), or if any run with masks got no traces (`failed`,
`incomplete run` or `other extraction`); runs without masks are only listed. On the
cluster, one job per mouse, from the repo folder:

```
mkdir -p slurm_logs
MINI2P_ENV=<env> sbatch scripts/slurm/extract_cellpose.sh config/pipeline_MY_71_R.toml
MINI2P_ENV=<env> sbatch scripts/slurm/extract_cellpose.sh config/pipeline_MY_72_L.toml
```

### Movies

`mini2p-movie` writes greyscale MP4s (H.264, which PowerPoint, Keynote and QuickTime play) of
a run at each stage of the preprocessing:

| Stage (`[movies]` switch) | File |
|---|---|
| raw (`stage_raw`) | the acquired TIFF (from the run's `source_tiff.json`, or `raw_tiff`) |
| bidiphase (`stage_bidiphase`) | `*_dynamic_bidiphase[_destriped].tif` (phase correction, and destriping) |
| undistorted (`stage_undistorted`) | `*_undistorted.tif` (+ distortion correction; cropped) |
| registered (`stage_registered`) | Suite2p's `data.bin` / `data_chan2.bin` (+ motion registration) |
| background removed (`stage_background_removed`) | `data_background_removed_<source>.tif` in the plane folder, written by the QC notebook's background step (+ background regressed out of every pixel; `background_source`: `vessel` mask or `non_roi`, every pixel outside the cell ROIs) |

Everything is set in the `[movies]` section of the config (see
`config/pipeline.example.toml`):

- **which run**: by name (`cohort`, `subject`, `session`, `run` under `derivatives_root`), or
  by path (`run_dir`: any folder laid out like a `run-XX/` folder, e.g. one the QC notebook
  made). If the config has both, `run_dir` is used and the by-name settings are ignored, with
  a warning; on the command line, `--run-dir` or a run by name (`--session` ...) overrides
  whichever the config uses. Then `variant`, and `alignment` (`"auto"`: the one
  `aligned_*` folder the variant has);
- **which frames**: `whole_recording` (it must be set), or `start_frame` to `end_frame`,
  0-based and both included (with the whole recording these two are ignored, with a warning);
- **which stages**: the five switches above (only `stage_registered` is on unless the
  config says otherwise), and **versions**: `unaveraged_movie`, `averaged_movie`;
- **behavior**: with `behavior = true`, every movie also gets a twin (`..._behavior_...`)
  with the run's behavior video on the left of the imaging, scaled to its height and in
  sync: each movie frame shows the video frame on screen at the middle of its imaging
  window, by pyControl time. It reads `run-XX/frame_times.npz` (imaging frames) and
  `run-XX/video_frame_times.npz` (video frames, and the video's path), which
  magnitude-bandit-analysis's `scripts/funcimg/reward_responses.ipynb` writes (steps 1 and
  1b); `behavior_video` gives the video if it has moved. Where a movie frame or the video
  has no time (outside the sync pulses, or after the video ends), the panel is black and
  labelled "behavior (no video)". The video is decoded from its start for every movie, so
  a frame range late in a long run waits for the video to reach it;
- **where to read and write**: `derivatives_root`, `raw_tiff`, `output_dir` (default
  `run-XX/<variant>/aligned_<channel>/<save_folder>/movies/`, beside the registration they are
  made from, whose `save_folder` also appears in their names if it is not `suite2p`; registering
  again into that `save_folder` deletes them with it. The raw, bidiphase and undistorted stages
  take only the frame count and rate from the registration, so each registration of a variant
  gets its own copy of those. Movies made before this, in `aligned_<channel>/movies/`, are left
  where they are; `~` works in all of them);
- **how they look**.

Suite2p must have finished on the run: it writes `ops.npy` only at the end. Then:

```bash
uv run mini2p-movie --config config/pipeline.toml
# a run folder by path instead of cohort/subject/session/run
uv run mini2p-movie --config config/pipeline.toml --run-dir ~/Desktop/example_ses/img
# any other setting can be overridden for one call (see --help), e.g. another session and run,
# or other frames (--start-frame / --end-frame imply --no-whole-recording)
uv run mini2p-movie --config config/pipeline.toml --session 225 --run 2 \
    --no-stage-raw --no-stage-bidiphase --no-stage-undistorted
```

or from Python, `movies.make_movies(movies.load_movie_settings(CONFIG, session=225))`.

- **unaveraged**: every frame, unsmoothed;
- **averaged**: each movie frame the mean of `average_frames` frames, in bins (`bin`:
  fewer frames, each covering more time, the usual choice for talks) or as a running mean
  (`rolling`: smooth in time at the full frame rate), optionally with spatial Gaussian
  smoothing (`spatial_sigma_px`, e.g. 1).

The functional (green) channel is on the left and the structural (red) channel on the right,
both in grey and labelled (`channel = "green"` or `"red"` for one alone). Contrast uses the QC
notebook's formula and defaults (black 1 %, white 99.8 %, gamma 1.0), but the percentiles are
taken per channel over a sample of the movie's own *frames*, not of the mean image, and fixed
for the whole movie, so slow brightness changes stay visible. Single frames are noisier than
the mean image, so the same percentiles give a wider range (a dimmer picture) than in the QC
panels, most of all in the unaveraged movie; each stage and version has its own range. Each
frame is labelled with the stage, the time from the start of the run, its frames and the
playback speed.

The TIFF stages take the channel order and file names from the run's own
`pipeline_settings.json`, not the current config. A run given by path without one (made by
the QC notebook, say) takes its channel order and acquired TIFF from its bidiphase TIFF's
`.phase.json`, whether distortion correction ran from its `.distortion.json`, and the rest
from the config, with a warning; if the acquired TIFF is no longer where the record says, the
file of that name beside the variant folder is used (`raw_tiff` overrides both). A run
processed without distortion correction has no undistorted stage (set
`stage_undistorted = false` for it). Every stage has the run's frames (with `max_timepoints`,
the first frames of the acquired TIFF), so a frame number is the same moment in each movie.
Existing movies are refused unless `overwrite = true`, and every stage's file must exist
before anything is written.

With `suite2p_crop = true` each registered movie also gets a copy (`_cropped_` in its name,
"cropped" in its label) cropped to the part of the frame that no frame's rigid or nonrigid
shifts wrap into: Suite2p shifts frames with a circular roll, so with large motion the edges
of the registered movie show pixels from the opposite edge. The region is computed from the
run's `ops.npy` (`qc.unwrapped_region`, as in the QC notebook) over the whole recording, so
every cropped movie of a run has the same size, and the copy takes its contrast from the
cropped frames. Only the registered stage is cropped: the earlier stages are not
motion-corrected, so they have no wrapped edges, and a fixed crop would not follow the
tissue. The cropped copy reads the registered binaries once more.

Single 7.5 Hz frames are mostly shot noise: for slides, bins of 5-10 frames with
`spatial_sigma_px = 1` at 4-10x speed usually read best. Movies must play at >= 1 frame/s.
Each movie reads its frames once more for itself (the unaveraged and averaged versions
separately), so whole-run movies read about 2 x 14 GB per TIFF stage over the share, and a
TIFF is read page by page from its start, so frames late in a run take longer to reach. Prefer
frame ranges for the TIFF stages; an unaveraged movie of a whole run is also large (1-2 GB).

### NATEX: transients, SNR and cleaned events per ROI

`mini2p-natex` runs the calcium-trace part of NATEX, the MINI2P toolbox's post-Suite2p app
(Zong et al., Cell 2022; [kavli-ntnu/MINI2P_toolbox](https://github.com/kavli-ntnu/MINI2P_toolbox)),
ported from MATLAB:

```bash
uv run mini2p-natex --config config/pipeline.toml \
    --plane-dir /path/to/run-01/with_distortion_correction/without_destriping/aligned_structural/suite2p/plane0
```

Per ROI, from the neuropil-corrected trace (`[fluorescence] neuropil_coefficient`, unless
`[natex] neuropil_coefficient` is set):

- **ΔF/F**: F0 is the 8th percentile in a running 30 s window, lifted by the mean distance
  between the trace and that percentile in the quietest stretches (local SD in the lowest
  10 % of its range);
- **significant transients**: the 2 Hz low-passed ΔF/F above twice its local SD for at least
  0.75 s, widened by 0.4 s on either side;
- **SNR**: median of the top 10 % of ΔF/F within transients minus the median outside them,
  over the SD of the whole ΔF/F;
- **cleaned events**: `spks` kept only within transients, minus their mean outside them,
  outliers capped, scaled to the peak ΔF/F; the **event count** is the frames with an event;
- **bad**: raw F zero throughout.

Results go to `<plane>/natex/` (or `--output-dir`): `natex_dff.npy`, `natex_f0.npy`,
`natex_dff_lowpassed.npy`, `natex_significant.npy`, `natex_events.npy` (ROIs x frames,
rows in `natex_rois.npy`), `natex_cells.csv` (SNR, event count, fraction of time in
transients, fraction of frames with F0 <= 0, bad) and `natex_settings.json`, with
`natex_qc.pdf`: SNR and event-count histograms, the ROIs coloured by SNR, and example
cells from highest to lowest SNR with
their transients shaded. The parameters are NATEX's defaults, set in `[natex]`; all ROIs are
used (`only_iscell = true` keeps Suite2p "cells" only, as NATEX does). Low SNR or few
transients flag ROIs to look at, or to leave out; the ΔF/F here is an alternative to the
maximin ΔF/F0 of the QC notebook, not a replacement.

Each step follows the MATLAB code. `smooth_percentile`, the transient loops of
`DetaF_T_baselinecorrect`, `CalculateSNR` and NATEXplorer's event clean-up are tested against
line-by-line transcriptions; `movstd` and `lowpass` against their documented behaviour. The
differences:

- MATLAB's `lowpass` (a minimum-order equiripple FIR) is approximated by a Kaiser-window FIR
  with the same band edges and attenuation, and the trace is reflected at its ends where
  MATLAB pads with zeros, so the first and last ~7 s can differ;
- ΔF/F is NaN where F0 <= 0 (MATLAB gives infinities); SNR then uses the other frames, and
  `undefined_fraction` in `natex_cells.csv` says how many frames were left out;
- arrays are saved as float32.

`movstd` with NATEX's non-integer windows (0.75 s and 30 s x 7.52 Hz) is taken to use MATLAB's
half-open window rule, t - k/2 <= j < t + k/2 (5 and 225 frames). One property of NATEX is kept
on purpose: a cell with events in fewer than ~0.1 % of frames loses them all to the outlier cap,
so its event count is 0. NATEX's tracking analysis (DeepLabCut), its combination with imaging,
its detection of one cell in several planes, and its GUI are not ported.

## QC notebook outputs

The QC notebook (`notebooks/qc_single_run.ipynb`) saves every plot it draws as png, pdf and
svg with a `.caption.txt` naming the recording, output folder and (for registration plots) the
registration. Plots of the preprocessing go in the variant folder it works on (e.g.
`run-01/with_distortion_correction/with_destriping/`) under `quality_control/<step>/`; plots that
depend on the registration go in that registration's Suite2p folder,
`<variant>/aligned_<channel>/<save_folder>/quality_control/<step>/`:

| Folder | In | Plots |
|---|---|---|
| `raw_mean/` | variant | mean of the first frames of the raw TIFF |
| `bidiphase/` | variant | phase per frame (or per chunk and its score curve), before/after bidiphase |
| `destriping/` | variant | before/after destriping |
| `distortion_correction/` | variant | before/after distortion correction |
| `motion_registration/` | registration | before/after registration, shift traces, nonrigid offsets, registered means and their crops, focus QC, chosen contrast (full frame and cropped) |
| `frame_order/` | registration | every stage's frames against the acquired TIFF |
| `fluorescence/` | registration | photon-free levels, F0 overview, mask alignment, background, top ROIs |

So registrations of one variant with different settings, each in its own
`[registration] save_folder` (e.g. `suite2p_rigid_sigma3`), keep their own plots. Registering
again into the same `save_folder` (with `overwrite = true`, and no Cellpose masks in that
`aligned_<channel>/` folder) replaces the folder and the old registration's plots with it.
Each registration plot is saved only for the registration of the configured `save_folder`: the
notebook refuses to save one drawn from another. `motion_registration/`, `frame_order/` and
`fluorescence/` folders left directly in `<variant>/quality_control/` by earlier versions of the
notebook belong to whichever registration ran last before the change, and can be deleted.
Plots behind a slider (manual chunk offset, contrast preview, one ROI at a time) are not saved;
the contrast you choose is.

The batch saves the same plots for every run it processes (`[batch] save_qc = true`, the
default), into the same folders (the captions, apart from the raw mean's, say the batch
saved them): `raw_mean/`,
`bidiphase/`, `destriping/`, `distortion_correction/`, and in the registration's
`motion_registration/` the before/after registration, shift traces, nonrigid offsets, cropped
registered means and focus QC. `frame_order/` is checked only with `qc_frame_order = true`, as it
reads every stage's TIFF again. The QC runs once the run's manifest says `complete`, in its own
process logging to `qc.log` beside the manifest, so a QC failure, or the job's time limit
reached during QC, never fails or reruns the run: the manifest's `qc.status` says `saved`,
`some plots failed`, `failed (exit code …)` or `interrupted` (`running` if the job was
killed outright). Each plot is drawn on its own;
`batch_qc_summary.json` in the registration's `quality_control/` lists each one's file, why it
was not drawn (e.g. `nonrigid_offsets` of a rigid registration) or why it failed (the traceback
is in `qc.log`). The choice is fixed when `mini2p-batch prepare` writes the task list, so a task
list prepared before QC existed runs none. To save the plots of a run processed without them:
`mini2p-run-qc --variant-dir run-XX/<distortion>/<destriping> [--frame-order]`.

The fluorescence plots need the Cellpose masks, so the batch extraction (`extract_all` in
`batch_and_exports.ipynb`) saves them for each newly extracted run, at the `[exports]`
contrast, when `save_qc` is on; its summary's `fluorescence_qc` says `saved`, `some plots
failed: …` or `not saved: …`. A photon-free level that cannot be measured fails its own plot;
the others are then drawn without subtracting it: their captions, `fluorescence_qc` and the
QC summary's `photon_free_level` say so. The interactive
plots (the contrast you choose, a chosen ROI, the vessel background) are only drawn in the
notebook.

The mean images stay beside `ops.npy`: `meanImg_{green,red}_contrast.png` and
`meanImg_{green,red}_raw.tif` (the whole frame), and `meanImg_cropped_{green,red}_contrast.png`
and `meanImg_cropped_{green,red}_raw.tif`, cropped to the region no frame's registration shifts
wrap into, with the contrast percentiles taken over the cropped image. The crop and contrast
are recorded in `meanImg_cropped.json`.

## From registration to ΔF/F0

1. **Register:** the pipeline above (bidiphase, optional destriping, distortion, Suite2p).
2. **Segment:** run Cellpose on the registered mean image, either
   `meanImg_green_contrast.png` (the contrast chosen in the QC notebook) or
   `meanImg_green_functional_contrast.png` (the batch export's fixed contrast), and save
   its `*_seg.npy`. The QC notebook's mask and ROI views use the contrast saved in the
   QC notebook.
3. **Extract:**
   `uv run mini2p-extract --config config/pipeline.toml --plane-dir RUN_DIR/.../suite2p/plane0 --seg MEAN_seg.npy`,
   or the extraction cell in the QC notebook. This builds Suite2p `stat` from the masks,
   extracts both channels with identical masks, classifies, deconvolves, and
   **replaces** `F`, `Fneu`, `stat`, `iscell`, `spks` (and `F_chan2`, `Fneu_chan2`) in
   that folder, recording what it did in `cellpose_extraction.json`. Nothing is written
   if the mask shape or frame rate does not match the plane.

   **Masks drawn on another registration** (e.g. one run on the first 1000 frames):
   pass that registration's mean image with `--mask-image`, or set `[qc] cellpose_image`.
   The masks are then shifted rigidly onto this plane's `meanImg`. Extraction refuses
   if the images do not match, if parts of the image need different shifts (more than
   `fluorescence.mask_shift_tolerance_px`), or if the shift exceeds
   `fluorescence.mask_max_shift_px`. Masks pushed mostly off the edge are dropped. The
   shift and match scores are saved in `cellpose_extraction.json`.
4. **Audit:** the "Fluorescence audit" section of the QC notebook shows F, Fneu,
   corrected F with its F0, ΔF/F0 and the green/red ratio for each ROI, and flags ROIs
   whose F0 is ever ≤ `fluorescence.min_f0`.

**Photon-free level.** A pixel that caught no photon should read 0: ScanImage measures
the detector's dark offset at the start of each acquisition and subtracts it. The offset
then drifts, on the Mini2P by tens of counts within a minute and up to ~100 in green and
~450 in red over a session, while cells give ~80 counts per pixel per frame. With
`[fluorescence] subtract_photon_free_level = true` (the default), the QC notebook
measures each frame's level on the raw TIFF and subtracts it from F, Fneu and the
background traces of each channel before ΔF/F0 (`photon_free.py`, `photon_free_io.py`).

- **How:** a frame's level is the centre of the peak of photon-free readings among each
  channel's dimmest pixels (`photon_free_pixel_percentile`, 5 %), picked in the mean of
  the first `photon_free_mask_frames` (500) raw frames with a 16 px border left out. A
  level that looks like a photon peak, sits on clipped values, or jumps by more than
  100 counts between frames stops the step with an error.
- **Why the raw TIFF:** interpolation in distortion correction and registration lifts the
  level measured on the binaries by ~8 counts. One level per frame suffices: bands of
  columns or rows differ from it by a fixed 3–5 counts at most.
- **Cached** in `photon_free_levels.npz` in the plane folder; the per-frame plot is saved
  in the registration's `quality_control/fluorescence/` as `photon_free_levels.{png,pdf,svg}`
  with a caption.
- **Refused settings:** destriping with `preserve_frame_mean = false` (it already removes
  each column's mean) and distortion correction with `crop_black_borders = false` (its
  zero-filled borders carry no offset).
- **Scope:** only the QC notebook's traces use it. The extraction outputs (`iscell`,
  `spks`) and NATEX still work on F and Fneu as extracted.

**What ΔF/F0 means here.** Suite2p's `preprocess` returns ΔF = Fcorr − F0, where
Fcorr = F − c·Fneu. The package recovers F0 explicitly and returns ΔF/F0, with ΔF and
F0 kept alongside. ΔF/F0 is NaN wherever F0 ≤ `min_f0`, since the ratio has no
meaning there. ΔF itself stays finite. The same applies to the green/red ratio,
Δ(G/R)/(G/R)0.

## Frame order

Every chunked step (bidiphase, destriping, distortion correction, registration) is checked
against the acquired TIFF by content, in the QC notebook ("Frame order") or with
`frame_order.check_frame_order(plane_dir, stages, run_settings)`. Each frame's mean per
channel, minus a ~4 s running mean, is a signature the corrections barely change.

- **Windows:** every 200 frames of a stage (the last window ending at the last frame) are
  matched against every position of the acquired TIFF: *in place*, *moved* (another position
  clearly better; the summary names it), *ambiguous* or *unclear* (no position matches, e.g.
  frames never written).
- **Frames:** each frame against the acquired frame at the same position, which finds blocks
  shorter than a window (one of the pipeline's 50- or 100-frame chunks out of place). The
  threshold follows each stage's own noise, so a stage that matches the acquired signature
  less closely (r below about 0.9) relies on the window check alone.
- A stage also fails if its file holds more frames than the run, or if it matches the other
  acquired channel better (swapped channels).

On the good example session (MY_71_R, 7 Aug 2026) every window of the bidiphase/destriped,
undistorted and registered stages is in place (r = 0.99-1.00 with the acquired channel, 0.3
with the other), with no mismatched frames; one dropped frame, two swapped 500-frame blocks
or two swapped 50-frame blocks put into its registered signature are found. Not covered: the
background-removed TIFF (removing the background takes most of the signature out), and a
block moved in from beyond the frames the run processed shows as *unclear*, not *moved*.
The tests also run the chunked bidiphase and distortion writers, with chunk sizes that do
not divide the recording, through this check.

## Output data type

Suite2p registers int16 frames: given any other type, its TIFF reader converts each frame
with a plain `astype(np.int16)`, which truncates towards zero (9.7 becomes 9, -0.7
becomes 0) and wraps values beyond -32768..32767 around silently (40000 becomes -25536).
So the pipeline writes the corrected and undistorted TIFFs as int16 itself
(`output_dtype = "int16"`, the default): each value is rounded to the nearest count and
clipped to the int16 range, one frame at a time. If anything is clipped the log warns
with the count, and above `max_clipped_fraction` (default 1e-4) the run stops instead.
Every writer writes to a `.partial` file that replaces the TIFF only once the run has
passed, so a stopped run keeps the previous TIFF and its sidecar together. The
`.phase.json` / `.distortion.json` sidecars record `output_dtype` and `clipped_values`.
Registration (the pipeline and the QC notebook alike) refuses a Suite2p input that is not
int16 when `output_dtype = "int16"`: it can only be a stale file or one written elsewhere
(with `distortion.mode = "cluster_full"` the cluster script, which this repository does
not control); with `"float32"` it only warns. The files are
half the size of float32 ones. `output_dtype = "float32"` writes the floats unchanged and
leaves the conversion to Suite2p (the equivalence tests use it, as the original notebook
did).

Runs processed with float32 TIFFs went through Suite2p's truncation, about -0.5 counts
on average wherever destriping or distortion correction made values non-integer, so they
differ slightly from runs processed since. Their sidecars have no `output_dtype` key; to
compare sessions processed before and after, rerun the older ones (`[batch]
rerun_completed_before`).

## Scan-phase correction

`[phase] method = "per_frame"` (the default) gives every frame its own odd-row shift:

1. **Measure.** One pass over the TIFF computes, for every frame of both channels, the
   even/odd row correlation at every shift within ±`max_shift_px` (each row's mean
   removed first, so stripes and brightness do not count).
2. **Choose.** The structural channel sets a frame's phase where its per-frame phases are
   *consistent* (at least `consistency_threshold` of the `consistency_window_frames`
   around it lie within `consistency_tolerance_px` of their running median) **and** the
   functional channel backs that running median. Backing is a local vote: over the
   `support_window_frames` around a frame, each functional frame's correlation at the
   structural phase minus at the functional long-window phase, as a t-like statistic
   (mean over its standard error). The structural phase is backed where that is at least
   `support_t_threshold`, or where it is within `agreement_px` of the long-window phase,
   unless the vote is at most -`contradict_t_threshold` and the two differ by more than
   `contradict_min_px`. The vote lets short excursions to another phase (the minority
   within the long window) follow the structural channel; a functional stretch with no
   signal gives no vote either way. Each frame then follows the majority of the
   `trust_window_frames` around it, so single doubtful frames do not switch channel.
   Everywhere else the functional channel's `fallback_window_frames` average is used.
   This is decided stretch by stretch, so a structural channel that is good in some
   parts of a session and pure noise in others is handled.
3. **Apply.** A second pass shifts each frame by its phase, destripes if enabled, and
   writes `<stem>_dynamic_bidiphase[_destriped].tif`. The output replaces an existing
   file only once it is complete.

Why both conditions: the structural channel's single frames carry about 15× more line
texture than GCaMP, so where it has tissue it follows phase jumps exactly. Where it
has none, its per-frame phases scatter, which consistency catches; but tissue-free
noise can also sit steadily near 0 px, which only the functional check catches. Picking
between two given shifts needs far less signal than finding the best shift, so a short
functional window is enough for that check.

Outputs beside the TIFF: `.phase.json` (settings, phase range, fraction of frames set
by the structural channel, `functional_stretches` as half-open frame ranges),
`.phase_frames.npz` (per frame: applied phase, which channel, each channel's own
phase, consistency, the functional fallback, correlation lost at the applied phase in
each channel, and the measured curves), and `.phase_frames.{png,pdf,svg}` with a
`.caption.txt`, for screening runs by eye (grey = functional channel used; spikes in
the lower panel = frames not fully fixed). The run log warns when phases reach the
search limit, when the structural channel set fewer than half the frames, and when the
config sets chunked-only settings, which per_frame ignores.

The default thresholds are provisional: they were set from two sessions, one with a
clean structural channel and one with none. A higher
`consistency_threshold` (0.8) or lower `agreement_px` rejects noise more reliably but
also rejects good structural frames around phase jumps, where the functional average
lags. Limitations: where the functional fallback is used, a jump inside its window is
smoothed over; and where the functional channel has too little signal to vote (e.g. it
is only noise), it can neither back nor contradict the structural channel, so the
structural phase is used only where it is also within `agreement_px` of the functional
long-window phase; the log warns when the structural channel set under half the frames.

`method = "chunked"` estimates one phase per chunk of `chunk_frames` (its settings and
the manual overrides apply only to it). A run's `pipeline_settings.json` without a
`method` is read as chunked.

## Layout

| Module | Layer | Contents |
|---|---|---|
| `config.py` | boundary | pydantic settings; output naming |
| `tiff_io.py` | I/O | chunked reads/writes of interleaved TIFFs |
| `bidiphase.py` | analysis | phase score, estimators, channel selection (chunked) |
| `frame_phase.py` | analysis | per-frame line correlation, consistency, channel choice, per-frame shifts |
| `destripe.py` | analysis | even/odd line-profile removal |
| `correction.py` | analysis + I/O | per-frame (two-pass) and per-chunk correction; TIFF, `.phase.json`, `.phase_frames.npz` writers |
| `calibration.py` | analysis + I/O | calibration `.mat` → anchor pairs, piecewise-affine warp map, valid crop |
| `distortion.py` | analysis + I/O | fixed-map warp; TIFF + `.distortion.json` writer |
| `registration.py` | I/O | Suite2p settings/db, run, output loaders |
| `pipeline.py`, `cli.py` | I/O | one recording end to end |
| `batch.py` | analysis + I/O | run planning (pure `decide_action`), manifests, workers |
| `qc.py`, `contrast.py`, `plots.py` | analysis / plotting | QC computations; figures accept `ax` |
| `qc_figures.py` | I/O | where the QC notebook saves its plots (`quality_control/<step>/`, in the variant or the registration folder) |
| `exports.py` | I/O | fixed-contrast exports and review PDFs |
| `rois.py` | analysis | Cellpose labels ↔ Suite2p `stat`, ROI outlines |
| `alignment.py` | analysis | rigid shift of Cellpose masks between two mean images |
| `fluorescence.py` | analysis | neuropil correction, F0, ΔF, ΔF/F0, G/R ratio, audit table |
| `extraction.py`, `plane.py` | I/O | Cellpose-mask extraction; loading a plane's traces and valid frames |
| `cellpose_batch.py` | I/O | extraction for every batch run; summary and mask-alignment review PDF |
| `natex.py` | analysis + I/O | NATEX port: ΔF/F, transients, SNR, cleaned events; results and QC PDF |
| `movies.py` | analysis + I/O | movies of each stage: frames, contrast, names (pure `plan_movie`); stage readers; MP4 writing |

Distortion calibration is part of the package (`calibration.py`): set
`distortion.transform_mat` to the calibration `.mat` and nothing else is needed. It is a port
of mini2p-preprocessing's `scripts/distortion_correct_full_recording.py`;
`tests/test_calibration.py` checks it against a verbatim copy
(`tests/reference/distortion_correct_full_recording.py`) on synthetic calibrations of both
`.mat` layouts. Older configs may still set `distortion.calibration_script_dir`: it is
ignored, with a warning to delete it.

`distortion.mode = "cluster_full"` still reads a TIFF that mini2p-preprocessing's SLURM
worker (`run_distortion_correction.slurm`) wrote with its own copy of the script, so a
change to that script is not reflected in `local_batched` runs, nor the other way round.

## Relation to the original notebook

`tests/test_equivalence.py` runs verbatim copies of the original notebook functions
(`tests/reference/original_notebook.py`) and the package on the same synthetic
TIFFs. It requires byte-identical corrected and undistorted TIFFs, identical
`.phase.json` / `.distortion.json` sidecars, and identical Suite2p settings and db,
across several setting combinations. Deliberate differences, none of which touch the
written pixels:

- Batch workers run `mini2p-preprocess` instead of re-executing the notebook with
  nbconvert, so there is no `preprocessing_log.ipynb`. Each run folder has
  `preprocess.log` and `pipeline_settings.json` (the exact settings used). The
  manifest records `pipeline_command`, `pipeline_config` and `worker_log`.
- Launching a batch re-plans from the manifests on disk, then copies the config to
  `batch_config_<UTC time>.toml` in the derivatives folder. Every worker reads that
  frozen copy, so editing `pipeline.toml` mid-batch cannot change runs already
  queued.
- A corrupt `source_tiff.json` stops planning with an error instead of being
  silently ignored.
- `distortion.mode` and `exports.expected_runs` must be stated in the config. The
  PDFs have their own `pdf_overwrite` flag.
- The QC figures use the same function that writes the TIFF, so in
  `second_pass_mode = "whole"` they now honour `manual_second_phase_by_start`, as
  the written data always did.
- The three copies of the contrast scaling are one function. For finite mean
  images the output is unchanged.

## Relation to `Convert_seg_to_stat` and `cellTV_functions_cohort3.py`

The extraction and ΔF/F0 code ports those two scripts. The differences are deliberate:

- **ΔF/F0 is a true ratio.** `get_dff` saved Suite2p's `preprocess` output as
  `DF_F0.npy`, but that output is ΔF, not divided by F0. `get_dff_GR` likewise
  returned Δ(G/R), not Δ(G/R)/(G/R)0.
- **The neuropil coefficient comes from the config.** `get_dff` and `get_dff_GR` used a
  hard-coded 0.7.
- **Suite2p's `prctile` baseline modifies its input in place,** so it is always given a
  copy. Its `constant` baseline takes one minimum across all ROIs together, so it is
  rejected rather than silently giving a pooled F0.
- **Extraction checks before writing.** It checks that the mask matches the plane's
  image size and that `ops["fs"]` matches the config, and it writes nothing if either
  differs. The script overwrote the files unconditionally.
- **Settings come from the config.** The settings used are written into `ops` from the
  config, both nested (`ops["extraction"]`, `ops["dcnv_preprocess"]`, which Suite2p
  1.x and its GUI read) and as the flat keys (`neucoeff`, `baseline`, ...) that older
  analysis code such as `get_dff` reads. The script only filled in missing flat keys,
  with `fs = 7.52` and `tau = 1.0` hard-coded, and left the nested values the GUI uses
  unchanged.
- **The classifier gets its activity features.** Like Suite2p's own pipeline,
  extraction now stores `snr`, `skew` and `std` in `stat` before classifying. Without
  them, `iscell` was computed from ROI shape alone. ROI sizes are also normalised to
  the median of all ROIs (`median=True`), as Suite2p does for Cellpose.
- **Extraction writes safely.** Registered binaries are found where `ops` says, and
  both channels are required when `ops["nchannels"]` is 2. Files are written under
  temporary names and then moved into place, so an interrupted write leaves the
  previous outputs intact. A single-channel extraction removes stale `F_chan2` and
  `Fneu_chan2`. `load_plane_traces` refuses folders whose files disagree on the ROI
  count.
- **Frame selections are checked.** Valid frames must be a boolean mask or strictly
  increasing indices, so a 0/1 mask saved as integers is rejected rather than read as
  frames 0 and 1. Traces containing NaN or inf are rejected before any baseline is
  computed.
- **The `plot_fluorescence_traces` crash is fixed.** It failed for one-channel data,
  because `plt.subplots(1, 1)` returns a single axis that it then indexed. Its
  replacements are `plot_trace_audit` and `plot_dff_trace`, which accept axes.
- **Not ported:** `get_funcimg_path`, `load_valid_frames`'s session-folder lookup and
  `load_dF_data`'s caching. They depend on the analysis repo's folder layout. Pass a
  `valid_frames.npz` path through `[qc] valid_frames` instead. ΔF/F0 for one plane is
  quick to recompute.

## Keep QC runs out of the batch tree

The batch planner treats any run folder that holds a `.phase.json` but no
`source_tiff.json` manifest as finished output, and skips it. The original batch
cell did the same. QC and batch runs now share the variant subfolder names, so a QC
run inside the derivatives tree would be taken as that run's batch output. Point
`[qc] run_dir` somewhere outside `derivatives_subject_dir`, and don't run the CLI by
hand inside it.

## Code map

A searchable page of every file and function (inputs, outputs, what it does), with the
processing steps, the output folders, the commands and the batch drawn out at the top. Build
it with `uv run python scripts/build_code_map.py`, into `build/code_map/` (git-ignored).
Descriptions come from docstrings; the definitions without one, the overview text and
schematics, and the module groups live in `docs/code_map/` (`descriptions.tsv`,
`overviews.toml`, `schematics/`). `docs/code_map/explanations.md` adds "In plain words"
sections for readers new to the methods. The script lists anything undescribed, and files a
group names that no longer exist (`--strict` makes an undescribed definition an error). On
every push to `main`, `.github/workflows/code-map.yml` rebuilds the page and publishes it at
<https://megyoung430.github.io/mini2p/> (GitHub Pages must be on, with GitHub Actions as its
source: repository Settings → Pages).

## Known issues, deliberately left for the follow-up fix step

1. Both the chunked `adjacent_line_score` and the per-frame curves pair each odd row
   only with the row above it, which biases the estimate on oblique structure. Line-locked stripes, which are still
   present during estimation when destriping is off, can also capture the peak.
2. `adjacent_line_score` returns `-inf` for a flat or non-finite image. If every
   candidate scores `-inf`, the chunk silently gets `-max_shift_px`.
3. `score_margin` compares the best shift with its immediate neighbour, so it
   measures how sharp the peak is rather than whether a rival peak exists.
4. Integer-only shifts make the chunked second pass nearly always return 0.
5. `two_step_registration = true` with `keep_raw_binary = false`. Suite2p's
   two-step registration needs the raw binary, so check whether it is being
   skipped.
6. With `output_dtype = "float32"`, values beyond the int16 range would wrap when
   Suite2p converts them (it uses a plain `astype(np.int16)`). The default `"int16"`
   rounds and clips them in the pipeline instead, and records how many were clipped.

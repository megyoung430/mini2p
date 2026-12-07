#!/bin/bash
# One SLURM job that extracts every run of a mouse's batch that has its Cellpose masks.
#
#   mini2p-extract-batch --config <pipeline.toml> --dry-run     # which runs have masks
#   mkdir -p slurm_logs && MINI2P_ENV=<env> sbatch scripts/slurm/extract_cellpose.sh <pipeline.toml>
#
# Submit from the repo folder, once per mouse (e.g. config/pipeline_MY_71_R.toml and
# config/pipeline_MY_72_L.toml); the log is slurm_logs/extract_<job id>.out there. The runs
# are those of [exports] run_subdir in its session range, the masks run-XX/<[batch]
# cellpose_seg>; the summary and mask-alignment PDF go in [exports] subject_dir. A run
# already extracted from the same masks and settings is kept, so resubmitting after a time
# limit or after segmenting more runs only extracts what is new (the summary and PDF are
# written at the end, so a job stopped at the time limit leaves only its log for them). Add
# --overwrite after the config to replace earlier extractions. The job fails if no run has
# masks, or if any run with masks got no traces (see the log and the summary).
#
#SBATCH --job-name=mini2p-extract
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00
#SBATCH --output=slurm_logs/extract_%j.out
# To be emailed when the job ends or fails, add your address:
# #SBATCH --mail-type=END,FAIL
# #SBATCH --mail-user=<you>@ucl.ac.uk

set -euo pipefail

# The mini2p environment: the folder whose bin/ holds mini2p-extract-batch.
ENV_DIR="${MINI2P_ENV:?set MINI2P_ENV to the mini2p environment (the folder holding bin/)}"
CONFIG="${1:?give the pipeline TOML of the mouse, e.g. config/pipeline_MY_71_R.toml}"
shift
if [[ ! -x "$ENV_DIR/bin/mini2p-extract-batch" ]]; then
    echo "No $ENV_DIR/bin/mini2p-extract-batch: MINI2P_ENV is not an up-to-date mini2p environment" >&2
    exit 1
fi

# Let numpy, numba, torch and Suite2p use the CPUs this job was given, and no more.
CPUS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS"
export NUMEXPR_NUM_THREADS="$CPUS" NUMBA_NUM_THREADS="$CPUS" MPLBACKEND=Agg

echo "$(date -Is) $(hostname) extracting from $CONFIG"
# exec, so SLURM's signals at the time limit reach Python directly. A plane being written
# then may keep temporary files; its earlier traces stay, and a resubmit extracts it again.
exec "$ENV_DIR/bin/mini2p-extract-batch" --config "$CONFIG" "$@"

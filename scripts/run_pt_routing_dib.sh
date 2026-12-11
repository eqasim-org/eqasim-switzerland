#!/bin/bash
# Run only PT calibration, with one routing pool matching the Slurm allocation.
#SBATCH --job-name=pt_routing_dib
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --constraint=AMD,EPYC_9654
#SBATCH --output=logs/%x_%j.log
#SBATCH --error=logs/%x_%j.err
set -eo pipefail
source ~/.bashrc
set -u
module load stack/2024-06
module load gcc/12.2.0
module load openjdk/25.0.2_10
module load maven
module load eth_proxy
export MAVEN_USE_ENV_PROXY=true
export CC=gcc CXX=g++
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:?Slurm CPU allocation is required}"
export CARGO_BUILD_JOBS=12
unset DISPLAY
repository_directory="${1:?Repository directory is required}"
config_path="${2:?Calibration config is required}"
cd "$repository_directory"
exec srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    uv run --offline python scripts/run_pt_routing_dib.py "$config_path"

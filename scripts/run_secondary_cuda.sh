#!/bin/bash
#SBATCH --job-name=secondary_cuda
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --gres=gpumem:8G
#SBATCH --time=04:00:00
set -eo pipefail
source ~/.bashrc
set -u
module load stack/2024-06
module load gcc/12.2.0
module load python/3.10.13
module load eth_proxy
export MAVEN_USE_ENV_PROXY=true
repository_directory="$1"
config_path="$2"
cd "$repository_directory"
export UV_PROJECT_ENVIRONMENT="$repository_directory/.venv-cuda"
export OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
unset DISPLAY
uv run --locked --no-default-groups --extra cuda python scripts/run_secondary_joint.py "$config_path"

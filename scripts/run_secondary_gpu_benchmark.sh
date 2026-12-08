#!/bin/bash
#SBATCH --job-name=secondary_gpu_benchmark
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --gpus=1
#SBATCH --gres=gpumem:8G
#SBATCH --time=00:30:00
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg
unset DISPLAY
uv run --locked --no-default-groups --extra cuda python -c 'import torch; from synthesis.population.spatial.secondary_nn.joint_runtime import select_device; print(torch.__version__, select_device("cuda"), torch.cuda.get_device_name(0))'
uv run --locked --no-default-groups --extra cuda python -m pytest tests/test_secondary_joint_runtime.py -q
uv run --locked --no-default-groups --extra cuda python scripts/benchmark_secondary_nn.py "$config_path" --batches 24 --cpu-threads 4 8

#!/bin/bash
# Author: dabdelkader

#SBATCH --job-name=sumo  # name f the job
#SBATCH -n 1                # Number of tasks
#SBATCH --cpus-per-task=48  # CPUs per task
#SBATCH --time=3-00:00:00   # Maximum runtime: three days
#SBATCH --mem-per-cpu=8G    # Memory per CPU
#SBATCH -o logs/%x_%j.log   # Output file
#SBATCH -e logs/%x_%j.log   # Error log file
#SBATCH --constraint=AMD,EPYC_9654

# Source the interactive shell config (for osmosis)
source ~/.bashrc

# -----------------------------------------
# Step 1: Load Required Modules
# -----------------------------------------

module load stack/2024-06
module load gcc/12.2.0
module load python/3.10.13
module load openjdk/25.0.2_10
module load maven
module load cmake xerces-c fox mesa-glu
module load eth_proxy
# Maven needs explicit settings to use the proxy exported by eth_proxy.
export MAVEN_USE_ENV_PROXY=true

export CC=gcc
export CXX=g++

# Limit nested numerical pools; Polars, Java and SUMO have separate thread settings.
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
# Polars uses the Slurm allocation independently of BLAS/OpenMP.
sumo_allocated_threads="${SLURM_CPUS_PER_TASK:-4}"
sumo_polars_threads="${POLARS_MAX_THREADS:-$sumo_allocated_threads}"
if ! [[ "$sumo_polars_threads" =~ ^[1-9][0-9]*$ ]]; then
    echo "POLARS_MAX_THREADS must be a positive integer" >&2
    exit 1
fi
if (( sumo_polars_threads > sumo_allocated_threads )); then
    sumo_polars_threads="$sumo_allocated_threads"
fi
export POLARS_MAX_THREADS="$sumo_polars_threads"

# source /cluster/home/dabdelkader/env/eqasim/bin/activate
# -----------------------------------------
# Step 3: Force it to unset the display
# -----------------------------------------
unset DISPLAY

# -----------------------------------------
# Step 4: Run the Job
# -----------------------------------------
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    cd -- "$SLURM_SUBMIT_DIR" || exit 1
else
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
fi

# Reruns resume the normal pipeline cache; the job name does not select a config.
# Optional: sbatch run_sumo.sh /path/to/another_config.yml
config_path="${1:-config_dib_sumo.yml}"
if [[ ! -f "$config_path" ]]; then
    echo "SUMO configuration not found: $config_path" >&2
    exit 1
fi
echo "Using config: $config_path"

uv run -m synpp "$config_path" --config:int threads "$sumo_allocated_threads" || exit $?
# -----------------------------------------
# Step 5: Print Confirmation
# -----------------------------------------
echo "Job completed."

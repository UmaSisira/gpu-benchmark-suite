#!/bin/bash
#SBATCH --job-name=gpu-benchmark-suite
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --array=0-3               # one array task per benchmark below

# ---------------------------------------------------------------------------
# Distributed benchmark sweep across a Slurm-managed GPU cluster.
#
# Each array task runs one benchmark end-to-end, so the full training /
# inference / portfolio-optimization / backtesting sweep finishes in
# wall-clock time roughly equal to a single benchmark's runtime instead
# of running all four serially on one node.
#
# Submit with:
#   sbatch slurm/submit_benchmark.sbatch
#
# Monitor with:
#   squeue -u $USER
#   sacct -j <jobid> --format=JobID,JobName,Elapsed,MaxRSS,State
# ---------------------------------------------------------------------------

set -euo pipefail
mkdir -p logs results

BENCHMARKS=("training" "inference" "portfolio-optimization" "backtesting")
BENCHMARK=${BENCHMARKS[$SLURM_ARRAY_TASK_ID]}

module load cuda/12.4 2>/dev/null || echo "no 'module' system found — assuming CUDA is already on PATH"

source .venv/bin/activate 2>/dev/null || echo "no virtualenv found — assuming dependencies are already installed"

echo "[node=$(hostname)] benchmarking ${BENCHMARK} on GPU ${CUDA_VISIBLE_DEVICES:-N/A}"

gpu-benchmark run \
    --benchmarks "${BENCHMARK}" \
    --device cuda \
    --batch-size 128 \
    --measured-iters 50 \
    --output "results/results_${BENCHMARK}_${SLURM_ARRAY_TASK_ID}"

echo "[node=$(hostname)] done: ${BENCHMARK}"

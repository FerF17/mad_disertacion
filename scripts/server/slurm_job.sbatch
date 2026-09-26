#!/usr/bin/env bash
# =============================================================================
# slurm_job.sbatch — Plantilla mínima de job SLURM para el pipeline de
# Hierarchical Demand Forecasting.
#
# Uso:
#   sbatch scripts/server/slurm_job.sbatch                # stage=all (default)
#   sbatch scripts/server/slurm_job.sbatch baselines       # stage=baselines
#
# Ajustar --mem, --cpus-per-task, --time y --partition según la cola real
# del cluster de la universidad (esto es un punto de partida razonable para
# el baseline S1-S3; ver docs/PROJECT_REFERENCE.md §11 para el presupuesto
# de cómputo medido).
# =============================================================================
#SBATCH --job-name=hier-forecasting
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.out
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
# Descomentar la siguiente línea cuando se implemente S4 (TFT, requiere GPU):
# #SBATCH --gres=gpu:1

set -euo pipefail

# El repo se asume clonado en el mismo path en el nodo de cómputo que en el
# nodo de login (NFS compartido). Ajustar si no es el caso.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p logs

STAGE="${1:-all}"

echo "SLURM job ${SLURM_JOB_ID:-N/A} en $(hostname), stage=${STAGE}"
bash scripts/server/run_pipeline.sh "$STAGE"

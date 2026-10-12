#!/usr/bin/env bash
# =============================================================================
# run_h25.sh — Análisis de sensibilidad H-25: re-predicción del TFT con el
# input_size real del modelo (168) en vez del default 112 del predict oficial.
# No reentrena: carga los modelos guardados y repite SOLO la predicción
# (6 predicciones por split: Config. A y B x 3 semillas), en UNA GPU.
#
# Uso:
#   bash scripts/server/run_h25.sh val     # validación
#   bash scripts/server/run_h25.sh test    # test (D-21): exige centinela propio
#   make tft-h25 | make tft-h25-test
#
# Variables de entorno:
#   GPU_IDS=""   id físico de la GPU a usar (se toma la primera de la lista; p. ej.
#                GPU_IDS="1"). Vacío = respeta CUDA_VISIBLE_DEVICES si ya está
#                definida, o usa la GPU 0.
#   SEEDS="1 2 3"  semillas
#   FORCE=0      1 = rehace las predicciones y permite sobrescribir el centinela de test
#
# Salidas: data/processed/forecasts/h25/, results/h25_sensitivity_{split}.csv,
# results/h25_bootstrap_{split}.json. NO toca results/test_results.csv ni los
# pronósticos oficiales. Log: logs/tft_h25_{split}.log. Idempotente.
# =============================================================================
set -euo pipefail

CONDA_ENV_NAME="hierarchical-forecasting"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SPLIT="${1:-}"
case "$SPLIT" in
    val|test) ;;
    *) echo "Uso: $0 {val|test}   (env: GPU_IDS=\"0\" SEEDS=\"1 2 3\" FORCE=0)"; exit 1 ;;
esac

SEEDS="${SEEDS:-1 2 3}"
FORCE="${FORCE:-0}"
GPU_IDS="${GPU_IDS:-}"
SEEDS_CSV="$(echo "$SEEDS" | xargs | tr ' ' ',')"

if [[ -n "${GPU_IDS// /}" ]]; then
    GPU="${GPU_IDS%% *}"
    if ! [[ "$GPU" =~ ^[0-9]+$ ]]; then
        echo " ✗ GPU_IDS inválido: '${GPU_IDS}'"; exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$GPU"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

ARGS=(--split "$SPLIT" --seeds "$SEEDS_CSV")
if [[ "$SPLIT" == "test" ]]; then
    ARGS+=(--allow-test)
    # Centinela propio del H-25 en test (el script Python lo vuelve a comprobar).
    if [[ -f results/h25_sensitivity_test.csv && "$FORCE" != "1" ]]; then
        echo " ✗ results/h25_sensitivity_test.csv ya existe: el H-25 en test (D-21) ya se hizo."
        echo "   Para repetirlo deliberadamente: FORCE=1 bash scripts/server/run_h25.sh test"
        exit 1
    fi
fi
if [[ "$FORCE" == "1" ]]; then
    ARGS+=(--force)
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/tft_h25_${SPLIT}.log"

echo "  → H-25 split=${SPLIT} en GPU ${CUDA_VISIBLE_DEVICES} (log: ${LOG})"
python -m src.models.tft_repredict "${ARGS[@]}" --check-only
python -m src.models.tft_repredict "${ARGS[@]}" 2>&1 | tee -a "$LOG"
echo "  ✓ H-25 ${SPLIT} completo: results/h25_sensitivity_${SPLIT}.csv, results/h25_bootstrap_${SPLIT}.json"

#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Ejecuta el pipeline del proyecto en el servidor universitario.
#
# Uso:
#   bash scripts/server/run_pipeline.sh [all|data|features|baselines|tft|tft-test|check]
#   make server-run STAGE=all
#
# `all` = data + features + baselines + tft (validación, S4) + empaquetado.
# `all` NO incluye `tft-test`: el test (D-21) se abre solo por decisión humana
# tras revisar el [GATE CRÍTICO] (results/tft_gate_val.json):
#   bash scripts/server/run_pipeline.sh tft-test      (o make tft-test)
# `tft` y `tft-test` aceptan N_GPUS, MAX_PARALLEL, SEEDS y FORCE (ver run_tft.sh).
#
# Cada etapa mapea a targets de make ya existentes. Los targets son
# idempotentes (verifican artefactos existentes antes de recomputar), así que
# volver a ejecutar este script tras una interrupción retoma donde quedó, sin
# necesidad de lógica de resume adicional aquí.
# =============================================================================
set -euo pipefail

CONDA_ENV_NAME="hierarchical-forecasting"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

STAGE="${1:-all}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
MANIFEST="$LOG_DIR/run_manifest.txt"

# ─── Activar el entorno conda ─────────────────────────────────────────────────
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

# ─── Registrar metadata del run en el manifest ────────────────────────────────
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo 'sin-git')"
HOSTNAME_="$(hostname)"
{
    echo "----------------------------------------------------------------"
    echo "run_pipeline.sh  stage=${STAGE}"
    echo "timestamp:  $(date -Iseconds)"
    echo "hostname:   ${HOSTNAME_}"
    echo "git commit: ${GIT_COMMIT}"
    echo "conda env:  ${CONDA_ENV_NAME}"
} >> "$MANIFEST"

run_stage() {
    local name="$1"
    shift
    local log_file="$LOG_DIR/${name}_${TIMESTAMP}.log"
    local start_ts end_ts duration

    echo ""
    echo "============================================================"
    echo " [$(date '+%Y-%m-%d %H:%M:%S')] INICIO etapa: ${name}"
    echo " Comando: $*"
    echo " Log:     ${log_file}"
    echo "============================================================"

    start_ts="$(date +%s)"
    # tee conserva la salida en pantalla y en el log con timestamps.
    if "$@" 2>&1 | while IFS= read -r line; do echo "[$(date '+%H:%M:%S')] $line"; done | tee "$log_file"; then
        end_ts="$(date +%s)"
        duration="$((end_ts - start_ts))"
        echo " [$(date '+%Y-%m-%d %H:%M:%S')] FIN etapa: ${name} (duración: ${duration}s)"
        echo "etapa=${name} inicio=$(date -d @"$start_ts" -Iseconds 2>/dev/null || echo "$start_ts") fin=$(date -d @"$end_ts" -Iseconds 2>/dev/null || echo "$end_ts") duracion_s=${duration}" >> "$MANIFEST"
    else
        end_ts="$(date +%s)"
        duration="$((end_ts - start_ts))"
        echo " [$(date '+%Y-%m-%d %H:%M:%S')] ✗ FALLÓ etapa: ${name} (duración: ${duration}s) — ver ${log_file}"
        echo "etapa=${name} FALLÓ duracion_s=${duration}" >> "$MANIFEST"
        exit 1
    fi
}

stage_data() {
    run_stage "data" make data etl-all
}

stage_features() {
    run_stage "features" make features-all features-check
}

stage_baselines() {
    run_stage "baselines" make baselines-all baselines-check
}

# S4 — Temporal Fusion Transformer (Config. A vs B). Cola de runs en paralelo
# (1 por GPU, MAX_PARALLEL=3 por la RAM del contenedor) en run_tft.sh.
stage_tft() {
    run_stage "tft" bash scripts/server/run_tft.sh val
}

stage_tft_test() {
    run_stage "tft-test" bash scripts/server/run_tft.sh test
}

stage_check() {
    run_stage "check" make etl-check features-check baselines-check
}

case "$STAGE" in
    all)
        stage_data
        stage_features
        stage_baselines
        stage_tft
        bash "$REPO_ROOT/scripts/server/pack_results.sh"
        ;;
    data)
        stage_data
        ;;
    features)
        stage_features
        ;;
    baselines)
        stage_baselines
        bash "$REPO_ROOT/scripts/server/pack_results.sh"
        ;;
    tft)
        stage_tft
        bash "$REPO_ROOT/scripts/server/pack_results.sh"
        ;;
    tft-test)
        stage_tft_test
        bash "$REPO_ROOT/scripts/server/pack_results.sh"
        ;;
    check)
        stage_check
        ;;
    *)
        echo "Uso: $0 [all|data|features|baselines|tft|tft-test|check]"
        exit 1
        ;;
esac

echo ""
echo "============================================================"
echo " ✓ run_pipeline.sh (stage=${STAGE}) completado."
echo "   Manifest: ${MANIFEST}"
echo "   Nota: los targets de make son idempotentes — si el proceso se"
echo "   interrumpe, volver a ejecutar este script retoma sin recomputar"
echo "   los artefactos ya generados."
echo "============================================================"

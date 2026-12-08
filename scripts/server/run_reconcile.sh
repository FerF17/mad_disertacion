#!/usr/bin/env bash
# =============================================================================
# run_reconcile.sh — S5 (D-30): bases AutoETS de L1-L11 y reconciliación
# jerárquica (Base, BU, TD, TD_avg, MinT-OLS, MinT-WLS) de los 4 modelos
# oficiales (TFT A/B, LightGBM A/B tweedie).
#
# Uso:
#   bash scripts/server/run_reconcile.sh val          # ETS + reconciliación + check (validación)
#   bash scripts/server/run_reconcile.sh test         # ídem en TEST (D-21/D-30, --allow-test)
#   bash scripts/server/run_reconcile.sh val ets      # solo las bases AutoETS
#   make reconcile-ets | reconcile | reconcile-ets-test | reconcile-test
#
# Variables de entorno:
#   N_JOBS=16   procesos de statsforecast para AutoETS (12.350 series x 13/5 orígenes)
#   FORCE=0     1 = recomputa aunque existan los artefactos (y permite repetir el test)
#   DRY_RUN=1   solo imprime los comandos (sin python ni conda)
#
# Recursos (estimados sobre el humo en FOODS_3, ver docs/DECISIONS.md D-30 en el tag git design-log): AutoETS es
# CPU puro (~0,15-0,25 s por serie y origen, ~2.000-3.000 s por origen en 1 hilo,
# ~3-4 min con 16 hilos; val ~45 min y test ~15 min en total); la reconciliación
# no usa GPU y pica del orden de 10-20 GB de RAM (hoja 30.490 x 364 días en
# float64 + frames de 11 M filas), con MinT/TD en 1 hilo.
#
# Test (D-21/D-30): el centinela es results/reconciliation_test.csv. Si existe y
# no hay FORCE=1 el script aborta antes de calcular nada. Nunca toca
# results/test_results.csv.
# =============================================================================
set -euo pipefail

CONDA_ENV_NAME="hierarchical-forecasting"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SPLIT="${1:-}"
STEP="${2:-all}"
case "$SPLIT" in
    val|test) ;;
    *) echo "Uso: $0 {val|test} [ets]   (env: N_JOBS=16 FORCE=0 DRY_RUN=0)"; exit 1 ;;
esac
case "$STEP" in
    all|ets) ;;
    *) echo "Uso: $0 {val|test} [ets]"; exit 1 ;;
esac

N_JOBS="${N_JOBS:-16}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
MANIFEST="$LOG_DIR/run_manifest.txt"

SPLIT_ARGS=(--split "$SPLIT")
if [[ "$SPLIT" == "test" ]]; then
    SPLIT_ARGS+=(--allow-test)
fi
FORCE_ARGS=()
if [[ "$FORCE" == "1" ]]; then
    FORCE_ARGS=(--force)
fi

run_cmd() {
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "  [DRY_RUN] $*"
    else
        "$@"
    fi
}

if [[ "$DRY_RUN" != "1" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"
fi

# ─── Centinela del test (D-21/D-30) ───────────────────────────────────────────
if [[ "$SPLIT" == "test" && "$STEP" == "all" ]]; then
    if [[ -f results/reconciliation_test.csv && "$FORCE" != "1" ]]; then
        echo " ✗ results/reconciliation_test.csv ya existe: el test (D-21/D-30) ya se reconcilió."
        echo "   Para repetirlo deliberadamente: FORCE=1 bash scripts/server/run_reconcile.sh test"
        exit 1
    fi
fi

START_ALL="$(date +%s)"
{
    echo "----------------------------------------------------------------"
    echo "run_reconcile.sh  split=${SPLIT} step=${STEP}"
    echo "timestamp:  $(date -Iseconds)"
    echo "hostname:   $(hostname)"
    echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'sin-git')"
    echo "N_JOBS=${N_JOBS} FORCE=${FORCE} DRY_RUN=${DRY_RUN}"
} >> "$MANIFEST"

echo ""
echo "============================================================"
echo " [$(date '+%Y-%m-%d %H:%M:%S')] Reconciliación split=${SPLIT} step=${STEP}"
echo " Logs: ${LOG_DIR}/reconcile_${SPLIT}_<paso>.log"
echo "============================================================"

timed_step() {
    # timed_step <nombre> <comando...>: ejecuta, registra duración y rc.
    local name="$1" log rc=0 t0 dur
    shift
    log="$LOG_DIR/reconcile_${SPLIT}_${name}.log"
    echo "  → [${name}] $*"
    t0="$(date +%s)"
    if [[ "$DRY_RUN" == "1" ]]; then
        run_cmd "$@"
    else
        set +e
        "$@" 2>&1 | tee -a "$log"
        rc="${PIPESTATUS[0]}"
        set -e
    fi
    dur="$(( $(date +%s) - t0 ))"
    echo "reconcile_${SPLIT} ${name} rc=${rc} duracion_s=${dur}" >> "$MANIFEST"
    if (( rc != 0 )); then
        echo " ✗ Falló el paso '${name}' (rc=${rc}, ${dur}s) — ver ${log}"
        exit "$rc"
    fi
    echo " ✓ ${name} (${dur}s)"
}

# 1) Bases AutoETS de L1-L11 (idempotente: salta si ets_levels_<split>.parquet existe).
timed_step ets python -m src.reconciliation.base_ets "${SPLIT_ARGS[@]}" \
    --n-jobs "$N_JOBS" ${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"}

if [[ "$STEP" == "ets" ]]; then
    echo "  Bases listas. Siguiente paso:  make reconcile$([[ "$SPLIT" == "test" ]] && echo -test)"
    echo "reconcile_${SPLIT} ets total_s=$(( $(date +%s) - START_ALL ))" >> "$MANIFEST"
    exit 0
fi

# 2) Reconciliación + bootstrap + heatmap (el centinela de test se escribe al final).
timed_step reconcile python -m src.reconciliation.hierarchical_reconciliation \
    "${SPLIT_ARGS[@]}" ${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"}

# 3) Verificación de artefactos.
timed_step check python -m src.reconciliation.hierarchical_reconciliation \
    "${SPLIT_ARGS[@]}" --check-only

TOTAL="$(( $(date +%s) - START_ALL ))"
echo ""
echo "============================================================"
echo " [$(date '+%Y-%m-%d %H:%M:%S')] Reconciliación split=${SPLIT} completa (${TOTAL}s)"
echo "   results/reconciliation_${SPLIT}.csv, results/bootstrap_reconciliation_${SPLIT}.json,"
echo "   figures/reconciliation_heatmap_${SPLIT}.png, data/processed/forecasts/reconciled/"
echo "============================================================"
echo "reconcile_${SPLIT} total_s=${TOTAL}" >> "$MANIFEST"
exit 0

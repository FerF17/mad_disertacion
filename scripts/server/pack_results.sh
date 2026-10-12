#!/usr/bin/env bash
# =============================================================================
# pack_results.sh — Empaqueta los resultados de un run en el servidor
# universitario para traerlos de vuelta a la máquina local.
#
# Uso:
#   bash scripts/server/pack_results.sh [--no-mlruns]
#   PACK_MODELS=0 bash scripts/server/pack_results.sh   # sin models/ (más liviano)
#   make server-pack
#
# PACK_MODELS=1 (por defecto) incluye models/ (boosters LightGBM y checkpoints
# de los TFT: models/tft_*, del orden de varios GB con 6 runs x val/test; los
# pronósticos y resultados no dependen de ellos). Usar PACK_MODELS=0 si el
# tarball resulta demasiado grande para scp.
#
# Genera server_results_<host>_<timestamp>.tar.gz en la raíz del repo.
# Archivos faltantes se omiten con una advertencia (no se aborta el empaquetado).
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

INCLUDE_MLRUNS=1
PACK_MODELS="${PACK_MODELS:-1}"
for arg in "$@"; do
    case "$arg" in
        --no-mlruns) INCLUDE_MLRUNS=0 ;;
        *) echo "Argumento desconocido: $arg (uso: pack_results.sh [--no-mlruns])"; exit 1 ;;
    esac
done

HOSTNAME_="$(hostname | tr -c 'A-Za-z0-9_.-' '_')"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
TARBALL="server_results_${HOSTNAME_}_${TIMESTAMP}.tar.gz"

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

echo "  → Empaquetando resultados en ${TARBALL}..."

# ─── Lista de archivos/directorios individuales a incluir ────────────────────
FILES=(
    "results/baseline_results.csv"
    "results/baseline_metrics.json"
    "results/shap_baseline_lgbm.csv"
    "results/wrmsse_weights.parquet"
    "results/data_quality_report.html"
    "figures/tft_tuning_history.png"
    "figures/tft_tuning_param_importances.png"
    "results/dl_results.csv"
    "results/tft_gate_val.json"
    "results/test_results.csv"
    "results/baseline_results_test.csv"
    "figures/reconciliation_heatmap_val.png"
    "figures/reconciliation_heatmap_test.png"
)

# ─── Archivos macro_*.json / macro_*.csv (comodín, pueden ser varios) ────────
shopt -s nullglob
MACRO_FILES=(results/macro_*.json results/macro_*.csv results/bootstrap_tft_*.json results/h25_sensitivity_*.csv results/h25_bootstrap_*.json results/reconciliation_*.csv results/bootstrap_reconciliation_*.json)
shopt -u nullglob

MANIFEST_COPY=""
if [[ -f "logs/run_manifest.txt" ]]; then
    MANIFEST_COPY="logs/run_manifest.txt"
fi

INCLUDED=()
MISSING=()

copy_into_stage() {
    local src="$1"
    if [[ -e "$src" ]]; then
        mkdir -p "$STAGE_DIR/$(dirname "$src")"
        cp -r "$src" "$STAGE_DIR/$src"
        INCLUDED+=("$src")
    else
        MISSING+=("$src")
    fi
}

for f in "${FILES[@]}" "${MACRO_FILES[@]}"; do
    copy_into_stage "$f"
done

# ─── Directorios completos ────────────────────────────────────────────────────
# `data/processed/forecasts` (H-18): pronósticos por serie del run full, que el
# bootstrap pareado (D-25) necesita. Los de `--dev` viven en `forecasts_dev/`
# y no se empaquetan. ~80-90 MB por run LightGBM.
# Los forecasts tft_*.parquet y *_test.parquet viven en esa misma carpeta.
# S5 (D-30): `ets_levels_{val,test}.parquet` (bases AutoETS de L1-L11) y
# `reconciled/` (hojas reconciliadas) viven dentro de `forecasts/`, así que ya
# viajan con ese directorio (~0,1-1 GB por modelo y estrategia).
PACK_DIRS=("logs" "data/processed/forecasts" "results/tuning")
if [[ "$PACK_MODELS" -eq 1 ]]; then
    PACK_DIRS+=("models")
else
    echo "  → PACK_MODELS=0: se omite models/ (incl. models/tft_*)."
fi
for d in "${PACK_DIRS[@]}"; do
    if [[ -d "$d" ]]; then
        mkdir -p "$STAGE_DIR/$d"
        cp -r "$d"/. "$STAGE_DIR/$d"/ 2>/dev/null || true
        INCLUDED+=("$d/")
    else
        MISSING+=("$d/")
    fi
done

if [[ "$INCLUDE_MLRUNS" -eq 1 ]]; then
    if [[ -d "mlruns" ]]; then
        mkdir -p "$STAGE_DIR/mlruns"
        cp -r "mlruns"/. "$STAGE_DIR/mlruns"/ 2>/dev/null || true
        INCLUDED+=("mlruns/")
    else
        MISSING+=("mlruns/")
    fi
else
    echo "  → --no-mlruns: se omite mlruns/ (puede ser grande)."
fi

if [[ -n "$MANIFEST_COPY" ]]; then
    mkdir -p "$STAGE_DIR/logs"
    cp "$MANIFEST_COPY" "$STAGE_DIR/$MANIFEST_COPY"
fi

echo ""
echo "  Incluidos:"
for f in "${INCLUDED[@]}"; do
    echo "    ✓ $f"
done
if [[ ${#MISSING[@]} -gt 0 ]]; then
    echo ""
    echo "  ⚠ Omitidos (no encontrados):"
    for f in "${MISSING[@]}"; do
        echo "    - $f"
    done
fi

tar -czf "$TARBALL" -C "$STAGE_DIR" .

SIZE="$(du -h "$TARBALL" | cut -f1)"
echo ""
echo "============================================================"
echo " ✓ Empaquetado: $REPO_ROOT/$TARBALL (${SIZE})"
echo ""
echo " Para traerlo a la máquina local, desde la máquina local ejecutar:"
echo "   scp $(whoami)@$(hostname -f 2>/dev/null || hostname):$REPO_ROOT/$TARBALL ."
echo ""
echo " Luego, en local:"
echo "   make import-results TARBALL=$TARBALL"
echo "============================================================"

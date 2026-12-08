#!/usr/bin/env bash
# =============================================================================
# import_results.sh — Importa en el repo LOCAL el tarball de resultados
# generado por scripts/server/pack_results.sh en el servidor universitario.
#
# Uso (Git Bash en Windows o bash en Linux/Mac):
#   bash scripts/import_results.sh ruta/al/server_results_<host>_<timestamp>.tar.gz
#   make import-results TARBALL=ruta/al/tarball.tar.gz
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TARBALL="${1:-}"
if [[ -z "$TARBALL" ]]; then
    echo "Uso: $0 <ruta-al-tarball.tar.gz>"
    exit 1
fi
if [[ ! -f "$TARBALL" ]]; then
    echo "  ✗ No se encontró el archivo: $TARBALL"
    exit 1
fi

echo "  → Extrayendo $TARBALL en $REPO_ROOT ..."
tar -xzf "$TARBALL" -C "$REPO_ROOT"
echo "  ✓ Extracción completa (results/, models/, logs/, mlruns/, data/processed/forecasts/ actualizados)."

# ─── Verificación rápida de los resultados baseline ───────────────────────────
echo ""
echo "  → Verificando resultados baseline (run_baselines --check-only)..."
CHECK_OK=1
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
    conda activate hierarchical-forecasting 2>/dev/null || true
fi
if ! python -m src.models.run_baselines --check-only; then
    CHECK_OK=0
    echo "  ⚠ La verificación falló o el entorno local no tiene las dependencias"
    echo "    instaladas. Revisar manualmente antes de commitear."
fi

# ─── Recordatorio de qué es commiteable según .gitignore ─────────────────────
echo ""
echo "============================================================"
echo " Importación completa. Próximos pasos:"
echo "============================================================"
echo ""
echo " 1) Revisar los resultados nuevos:"
echo "      git status"
echo ""
echo " 2) Los siguientes artefactos SÍ son commiteables (excepciones ya"
echo "    declaradas en .gitignore, ver D-11/H-07/H-08 en el registro de diseño, tag git design-log):"
echo "    S3 (baselines):"
echo "      git add results/baseline_results.csv results/baseline_metrics.json results/shap_baseline_lgbm.csv"
echo "    S4 (TFT, validación y prueba):"
echo "      git add results/dl_results.csv results/tft_gate_val.json results/bootstrap_tft_*.json results/test_results.csv results/baseline_results_test.csv"
echo "      git add results/tuning/tft_best_params.json results/tuning/tft_trials.csv figures/tft_tuning_*.png"
echo "    S5 (reconciliación y sensibilidad H-25):"
echo "      git add results/reconciliation_*.csv results/bootstrap_reconciliation_*.json results/h25_sensitivity_*.csv results/h25_bootstrap_*.json figures/reconciliation_heatmap_*.png"
echo ""
echo "    (results/wrmsse_weights.parquet también está excluido de .gitignore"
echo "    si cambió y corresponde commitearlo)."
echo ""
echo " 3) logs/ y server_results_*.tar.gz NO se commitean (ya están en .gitignore)."
echo ""
if [[ "$CHECK_OK" -eq 1 ]]; then
    echo " ✓ Verificación de resultados baseline: OK."
else
    echo " ⚠ Verificación de resultados baseline: revisar antes de commitear."
fi
echo ""
echo " 4) Commitear con un mensaje que referencie el run del servidor, ej.:"
echo "      git commit -m \"feat(S3): incorporar resultados baseline del servidor universitario\""
echo "============================================================"

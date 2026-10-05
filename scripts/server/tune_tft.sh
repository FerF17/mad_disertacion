#!/usr/bin/env bash
# =============================================================================
# tune_tft.sh — HPO del TFT con Optuna (Fase 4) en el servidor: 1 worker por GPU.
#
# Uso:
#   bash scripts/server/tune_tft.sh            # 4 workers (GPU 0..3) + resumen
#   N_GPUS=2 bash scripts/server/tune_tft.sh   # menos GPU
#   make tft-tune                              # equivalente
#   make tft-tune-summary                      # solo el resumen (JSON/CSV/figuras)
#
# Cada worker corre `python -m src.models.tune_tft --worker` con
# CUDA_VISIBLE_DEVICES=<i> y registra en logs/tft_tune_worker<i>.log. Todos
# comparten el journal de Optuna (results/tuning/tft_A_dev.journal); el tope de
# 32 trials se aplica sobre el estudio compartido. Al terminar los workers se
# ejecuta `--summarize` (results/tuning/tft_best_params.json, tft_trials.csv y
# figuras). Seguro de relanzar: el journal se reanuda (load_if_exists) y, si ya
# hay 32 trials terminados, los workers salen sin hacer nada.
#
# Requiere el feature store de desarrollo (FOODS_3, dev=True). Si falta:
#   make etl-m5-dev feature-store-dev features-dev
# =============================================================================
set -euo pipefail

CONDA_ENV_NAME="hierarchical-forecasting"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

N_GPUS="${N_GPUS:-4}"
LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"

# ─── Activar el entorno conda ─────────────────────────────────────────────────
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

# ─── Falla temprano si falta el dato de desarrollo (FOODS_3) ──────────────────
if ! python - <<'EOF'
import sys
from src.config import FEATURES_FINAL_DEV_DIR
ok = FEATURES_FINAL_DEV_DIR.is_dir() and any(FEATURES_FINAL_DEV_DIR.rglob("*.parquet"))
sys.exit(0 if ok else 1)
EOF
then
    echo " ✗ Falta el feature store de desarrollo (FOODS_3): data/processed/features_final_dev/"
    echo "   Construirlo con:  make etl-m5-dev feature-store-dev features-dev"
    exit 1
fi

echo ""
echo "============================================================"
echo " [$(date '+%Y-%m-%d %H:%M:%S')] HPO del TFT: ${N_GPUS} worker(s), 1 por GPU"
echo " Logs: ${LOG_DIR}/tft_tune_worker<i>.log"
echo "============================================================"

PIDS=()
for ((i = 0; i < N_GPUS; i++)); do
    CUDA_VISIBLE_DEVICES="$i" python -m src.models.tune_tft \
        --worker --worker-id "$i" \
        >> "$LOG_DIR/tft_tune_worker${i}.log" 2>&1 &
    PIDS+=("$!")
    echo "  worker $i (GPU $i) → PID ${PIDS[$i]}"
    # Escalona el arranque: evita que los workers creen el estudio a la vez.
    sleep 5
done

FAILED=0
for ((i = 0; i < N_GPUS; i++)); do
    if ! wait "${PIDS[$i]}"; then
        echo " ✗ worker $i falló — ver ${LOG_DIR}/tft_tune_worker${i}.log"
        FAILED=1
    fi
done

# El resumen se escribe aunque algún worker haya fallado: los trials de los
# demás siguen siendo válidos.
echo "  → Resumiendo el estudio..."
python -m src.models.tune_tft --summarize

echo ""
echo "============================================================"
echo " [$(date '+%Y-%m-%d %H:%M:%S')] HPO del TFT terminado."
echo "   Mejores parámetros: results/tuning/tft_best_params.json"
echo "   Trials:             results/tuning/tft_trials.csv"
echo "============================================================"
exit "$FAILED"

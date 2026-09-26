#!/usr/bin/env bash
# =============================================================================
# setup_env.sh — Prepara el entorno del proyecto en el servidor universitario.
# Idempotente: puede ejecutarse varias veces sin romper nada.
#
# Uso:
#   bash scripts/server/setup_env.sh
#   make server-setup
# =============================================================================
set -euo pipefail

CONDA_ENV_NAME="hierarchical-forecasting"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

echo "============================================================"
echo " setup_env.sh — Hierarchical Demand Forecasting"
echo " Repo: $REPO_ROOT"
echo "============================================================"

# ─── 1. Detectar conda o mamba ────────────────────────────────────────────────
CONDA_BIN=""
if command -v mamba >/dev/null 2>&1; then
    CONDA_BIN="mamba"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BIN="conda"
else
    echo "  ✗ No se encontró 'conda' ni 'mamba' en el PATH."
    echo "    Instalar Miniconda: https://docs.conda.io/projects/miniconda/en/latest/"
    exit 1
fi
echo "  ✓ Gestor de entornos detectado: $CONDA_BIN"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

# ─── 2. Crear o actualizar el entorno ─────────────────────────────────────────
if conda env list | grep -qE "^${CONDA_ENV_NAME}\s"; then
    echo "  → Entorno '${CONDA_ENV_NAME}' ya existe. Actualizando (--prune)..."
    "$CONDA_BIN" env update -n "$CONDA_ENV_NAME" -f environment.yml --prune
else
    echo "  → Creando entorno '${CONDA_ENV_NAME}' desde environment.yml..."
    "$CONDA_BIN" env create -f environment.yml
fi
echo "  ✓ Entorno '${CONDA_ENV_NAME}' listo."

conda activate "$CONDA_ENV_NAME"

# ─── 3. Detección de GPU ──────────────────────────────────────────────────────
echo ""
echo "  → Detectando GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  ✓ GPU detectada:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/      /'
    CUDA_VERSION="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' || true)"
    echo ""
    echo "  ── Para usar la GPU con torch (necesario para S4 / TFT), reinstalar torch"
    echo "     con la build CUDA correspondiente (ver environment.yml, sección pip):"
    if [[ "$CUDA_VERSION" == 12.* ]]; then
        echo "       pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu121"
    elif [[ "$CUDA_VERSION" == 11.* ]]; then
        echo "       pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu118"
    else
        echo "       pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu121   # (CUDA 12.x)"
        echo "       pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu118   # (CUDA 11.x)"
    fi
    echo "     Verificar CUDA detectada arriba en la salida de nvidia-smi."
else
    echo "  ⚠ No se detectó GPU (nvidia-smi no disponible)."
    echo "    El baseline (S1-S3) no la necesita. Solo será necesaria para S4 (TFT)."
fi

# ─── 4. Verificar .env ────────────────────────────────────────────────────────
echo ""
echo "  → Verificando archivo .env..."
if [[ ! -f .env ]]; then
    echo "  ✗ No existe .env en la raíz del repo."
    echo "    Copiar desde local: scp .env usuario@servidor:$REPO_ROOT/.env"
    echo "    o crear a partir de .env.example y completar credenciales."
else
    MISSING=()
    for VAR in FRED_API_KEY KAGGLE_USERNAME KAGGLE_KEY; do
        if ! grep -qE "^${VAR}=.+" .env || grep -qE "^${VAR}=.*(your_|_here)" .env; then
            MISSING+=("$VAR")
        fi
    done
    if [[ ${#MISSING[@]} -eq 0 ]]; then
        echo "  ✓ .env existe y contiene FRED_API_KEY y credenciales KAGGLE."
    else
        echo "  ✗ .env existe pero faltan o no están completadas estas variables:"
        for VAR in "${MISSING[@]}"; do
            echo "      - $VAR"
        done
    fi
    # Nota: no se requiere CENSUS_API_KEY — la fuente US Census fue removida del
    # alcance del proyecto (ver Makefile: ya no existe el target etl-census).
fi

# ─── 5. RAM / CPU disponibles ─────────────────────────────────────────────────
echo ""
echo "  → Recursos del servidor:"
if command -v free >/dev/null 2>&1; then
    free -g | sed 's/^/      /'
    RAM_GB="$(free -g | awk '/^Mem:/{print $2}')"
else
    echo "      (comando 'free' no disponible; no se pudo medir RAM)"
    RAM_GB=""
fi
if command -v nproc >/dev/null 2>&1; then
    CPUS="$(nproc)"
    echo "      CPUs disponibles: $CPUS"
else
    echo "      (comando 'nproc' no disponible; no se pudo medir CPUs)"
fi

echo ""
if [[ -n "${RAM_GB:-}" ]]; then
    if [[ "$RAM_GB" -lt 64 ]]; then
        echo "  ⚠ ADVERTENCIA: RAM detectada (~${RAM_GB} GB) < 64 GB recomendados."
        echo "    El baseline LightGBM Config B necesita ~50-52 GB de pico extrapolado"
        echo "    sobre el M5 completo (ver docs/PROJECT_REFERENCE.md §11). Si el run"
        echo "    falla por OOM, usar un nodo con más RAM o reducir los orígenes de"
        echo "    validación (ver docs/SERVIDOR.md, sección de troubleshooting)."
    else
        echo "  ✓ RAM detectada (~${RAM_GB} GB) ≥ 64 GB recomendados."
    fi
fi

echo ""
echo "============================================================"
echo " ✓ setup_env.sh completado."
echo "   Siguiente paso: bash scripts/server/run_pipeline.sh [all|data|features|baselines|check]"
echo "   o vía sbatch: sbatch scripts/server/slurm_job.sbatch"
echo "============================================================"

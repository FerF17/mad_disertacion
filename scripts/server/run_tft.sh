#!/usr/bin/env bash
# =============================================================================
# run_tft.sh — Fase 5: runs finales del TFT (Config. A y B x 3 semillas) con los
# hiperparámetros ganadores congelados (D-26/H-21), 1 proceso por GPU.
#
# Uso:
#   bash scripts/server/run_tft.sh val     # validación + ensambles + [GATE CRÍTICO]
#   bash scripts/server/run_tft.sh test    # test (D-21): solo tras revisar el gate
#   make tft | make tft-test
#
# Variables de entorno:
#   N_GPUS=4        GPUs disponibles (CUDA_VISIBLE_DEVICES=0..N_GPUS-1)
#   MAX_PARALLEL    procesos simultáneos máximos (efectivo: min(N_GPUS, MAX_PARALLEL));
#                   por defecto 3 en val y 2 en test (ver "Recursos")
#   GPU_IDS=""      ids físicos de GPU a usar, separados por espacios (p. ej.
#                   GPU_IDS="0 1 3"); se usan los primeros NPAR y NPAR pasa a
#                   min(NPAR, nº de ids). Vacío = GPUs 0..NPAR-1 (comportamiento
#                   por defecto). Motivo: la GPU física 2 del servidor tenía ~71,5 GB
#                   ocupados por un proceso externo invisible desde el contenedor
#                   (H-22) y B s3 falló con CUDA OOM; así se excluye esa GPU.
#   SEEDS="1 2 3"   semillas por configuración
#   FORCE=0         1 = recomputa aunque el artefacto exista (y permite
#                   sobrescribir results/test_results.csv)
#   DRY_RUN=1       solo imprime los comandos y simula cada trabajo con sleep
#                   (sin python, sin pre-chequeos de conda/torch/RAM)
#
# Recursos (H200 de 141 GB, contenedor de 128 GB de RAM EXACTOS): cada run usa
# ~83 GB de GPU (1 proceso por GPU como máximo) y pica ~37,5 GB de RAM. Con 4
# procesos simultáneos serían ~150 GB de RAM > 128 GB (OOM del contenedor), por
# eso MAX_PARALLEL=3 por defecto aunque haya 4 GPU. No subirlo a 4.
# En test el panel de train llega a 2015-12-31 (4 años en vez de 3, ~33% más
# filas): ~50 GB por proceso, y 3 procesos (~150 GB) tampoco caben. Por eso el
# default de test es 2. Subirlo solo si el pico de RAM medido en los logs de
# val (`pico RAM≈`) lo permite.
#
# Cola (de más caro a más barato): B s1, B s2, B s3, A s1, A s2, A s3. Si un
# trabajo falla se registra y siguen los demás; al final exit != 0 y no se
# ensambla la config a la que le falte una semilla. Los runs son idempotentes.
#
# val:  cola -> ensamble por config -> check-only -> `run_dl gate`
#       (no lanza el test).
# test: centinela D-21 (aborta si existe results/test_results.csv sin FORCE=1),
#       exige results/tft_gate_val.json -> cola -> ensamble -> check-only ->
#       run_test_baselines -> run_dl test-report.
# =============================================================================
set -euo pipefail

CONDA_ENV_NAME="hierarchical-forecasting"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SPLIT="${1:-}"
case "$SPLIT" in
    val|test) ;;
    *) echo "Uso: $0 {val|test}   (env: N_GPUS=4 MAX_PARALLEL=3|2 GPU_IDS=\"0 1 3\" SEEDS=\"1 2 3\" FORCE=0 DRY_RUN=0)"; exit 1 ;;
esac

N_GPUS="${N_GPUS:-4}"
if [[ "$SPLIT" == "test" ]]; then _DEFAULT_PAR=2; else _DEFAULT_PAR=3; fi
MAX_PARALLEL="${MAX_PARALLEL:-$_DEFAULT_PAR}"
SEEDS="${SEEDS:-1 2 3}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
CONFIGS=(B A)   # orden: B (más caro) primero

LOG_DIR="$REPO_ROOT/logs"
mkdir -p "$LOG_DIR"
MANIFEST="$LOG_DIR/run_manifest.txt"

# Paralelismo efectivo
NPAR="$MAX_PARALLEL"
if (( N_GPUS < NPAR )); then NPAR="$N_GPUS"; fi
if (( NPAR < 1 )); then echo " ✗ N_GPUS y MAX_PARALLEL deben ser >= 1"; exit 1; fi

# GPU_IDS opcional: lista de GPUs físicas a usar (vacío = 0..NPAR-1)
GPU_IDS="${GPU_IDS:-}"
GPU_LIST=()
if [[ -n "${GPU_IDS// /}" ]]; then
    for id in $GPU_IDS; do
        if ! [[ "$id" =~ ^[0-9]+$ ]] || (( id >= N_GPUS )); then
            echo " ✗ GPU_IDS inválido: '${id}' (deben ser enteros en 0..$((N_GPUS - 1)))"; exit 1
        fi
        GPU_LIST+=("$id")
    done
    if (( ${#GPU_LIST[@]} < NPAR )); then NPAR="${#GPU_LIST[@]}"; fi
    GPU_LIST=("${GPU_LIST[@]:0:NPAR}")
fi

# Argumentos comunes según el split
SPLIT_ARGS=()
if [[ "$SPLIT" == "test" ]]; then
    SPLIT_ARGS=(--split test --allow-test)
fi
FORCE_ARGS=()
if [[ "$FORCE" == "1" ]]; then
    FORCE_ARGS=(--force)
fi

# Los trabajos de GPU y los pasos posteriores pasan por aquí: en DRY_RUN solo
# se imprime el comando.
run_cmd() {
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "  [DRY_RUN] $*"
    else
        "$@"
    fi
}

# ─── Pre-chequeos ─────────────────────────────────────────────────────────────
if [[ "$DRY_RUN" != "1" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"

    if ! python - "$N_GPUS" <<'EOF'
import sys
import torch
need = int(sys.argv[1])
ok = torch.cuda.is_available() and torch.cuda.device_count() >= need
print(f"  CUDA disponible={torch.cuda.is_available()} GPUs={torch.cuda.device_count()} (se piden {need})")
sys.exit(0 if ok else 1)
EOF
    then
        echo " ✗ No hay CUDA o hay menos de N_GPUS=${N_GPUS} GPU visibles."
        exit 1
    fi

    if command -v free >/dev/null 2>&1; then
        AVAIL_GB="$(free -g | awk '/^Mem:/ {print $7}')"
        NEED_GB="$((NPAR * 40))"
        if [[ -n "$AVAIL_GB" ]] && (( AVAIL_GB < NEED_GB )); then
            echo " ⚠ RAM disponible ${AVAIL_GB} GB < ${NEED_GB} GB (${NPAR} procesos x ~40 GB). Riesgo de OOM; considerar MAX_PARALLEL menor."
        fi
    fi

    if [[ ! -f results/tuning/tft_best_params.json ]]; then
        echo " ✗ Falta results/tuning/tft_best_params.json: los runs finales deben usar los"
        echo "   hiperparámetros ganadores congelados (D-26/H-21). Ejecutar antes: make tft-tune"
        exit 1
    fi
fi

if [[ "$SPLIT" == "test" ]]; then
    # Centinela D-21: el test se abre una sola vez.
    if [[ -f results/test_results.csv && "$FORCE" != "1" ]]; then
        echo " ✗ results/test_results.csv ya existe: el test (D-21) ya se evaluó."
        echo "   Para repetirlo deliberadamente: FORCE=1 bash scripts/server/run_tft.sh test"
        exit 1
    fi
    # Exige que el gate de validación se haya generado y revisado.
    if [[ "$DRY_RUN" != "1" && ! -f results/tft_gate_val.json ]]; then
        echo " ✗ Falta results/tft_gate_val.json: ejecutar y revisar primero el gate (make tft && make tft-gate)."
        exit 1
    fi
fi

SEEDS_CSV="$(echo "$SEEDS" | xargs | tr ' ' ',')"

# ─── Cola de trabajos ─────────────────────────────────────────────────────────
JOBS=()
for c in "${CONFIGS[@]}"; do
    for s in $SEEDS; do
        JOBS+=("${c}:${s}")
    done
done

START_ALL="$(date +%s)"
{
    echo "----------------------------------------------------------------"
    echo "run_tft.sh  split=${SPLIT}"
    echo "timestamp:  $(date -Iseconds)"
    echo "hostname:   $(hostname)"
    echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'sin-git')"
    echo "N_GPUS=${N_GPUS} MAX_PARALLEL=${MAX_PARALLEL} (efectivo ${NPAR}) GPU_IDS="${GPU_IDS}" SEEDS=\"${SEEDS}\" FORCE=${FORCE} DRY_RUN=${DRY_RUN}"
} >> "$MANIFEST"

echo ""
echo "============================================================"
echo " [$(date '+%Y-%m-%d %H:%M:%S')] TFT split=${SPLIT}"
echo " Trabajos (${#JOBS[@]}): ${JOBS[*]}"
echo " GPUs: ${N_GPUS}   GPU_IDS: ${GPU_IDS:-(0..NPAR-1)}   Paralelismo efectivo: ${NPAR}   FORCE=${FORCE}   DRY_RUN=${DRY_RUN}"
echo " Logs: ${LOG_DIR}/tft_${SPLIT}_<config>_s<semilla>.log"
echo "============================================================"

declare -A PID_JOB=()    # pid -> "C:S"
declare -A PID_GPU=()    # pid -> gpu
declare -A PID_START=()  # pid -> epoch inicio
declare -A JOB_DUR=()    # "C:S" -> duración (s)
declare -A JOB_RC=()     # "C:S" -> código de salida
FREE_GPUS=()
if (( ${#GPU_LIST[@]} > 0 )); then
    FREE_GPUS=("${GPU_LIST[@]}")
else
    for ((g = 0; g < NPAR; g++)); do FREE_GPUS+=("$g"); done
fi
FAILED=()

launch() {
    local job="$1" gpu="$2" c s log
    c="${job%%:*}"; s="${job##*:}"
    log="$LOG_DIR/tft_${SPLIT}_${c}_s${s}.log"
    local cmd=(python -m src.models.tft --config "$c" --seed "$s" ${SPLIT_ARGS[@]+"${SPLIT_ARGS[@]}"} ${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"})
    echo " [$(date '+%H:%M:%S')] lanzo ${c} s${s} en GPU ${gpu} -> ${log}"
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "  [DRY_RUN] CUDA_VISIBLE_DEVICES=${gpu} ${cmd[*]}"
        ( sleep "$(( (RANDOM % 2) + 1 ))"; echo "simulado ${c} s${s} GPU ${gpu}" >> "$log" ) &
    else
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" >> "$log" 2>&1 &
    fi
    local pid=$!
    PID_JOB[$pid]="$job"; PID_GPU[$pid]="$gpu"; PID_START[$pid]="$(date +%s)"
}

# Reaps de un PID terminado: registra, libera la GPU.
reap() {
    local pid="$1" rc=0 job gpu dur
    wait "$pid" || rc=$?
    job="${PID_JOB[$pid]}"; gpu="${PID_GPU[$pid]}"
    dur="$(( $(date +%s) - PID_START[$pid] ))"
    JOB_DUR[$job]="$dur"; JOB_RC[$job]="$rc"
    if (( rc != 0 )); then
        FAILED+=("$job")
        echo " [$(date '+%H:%M:%S')] ✗ FALLÓ ${job%%:*} s${job##*:} (rc=${rc}, ${dur}s) — ver ${LOG_DIR}/tft_${SPLIT}_${job%%:*}_s${job##*:}.log"
    else
        echo " [$(date '+%H:%M:%S')] ✓ ok ${job%%:*} s${job##*:} (GPU ${gpu}, ${dur}s)"
    fi
    FREE_GPUS+=("$gpu")
    unset "PID_JOB[$pid]" "PID_GPU[$pid]" "PID_START[$pid]"
}

# Planificador: sondeo de PIDs (portable; no requiere wait -n).
NEXT=0
while (( NEXT < ${#JOBS[@]} || ${#PID_JOB[@]} > 0 )); do
    while (( NEXT < ${#JOBS[@]} && ${#FREE_GPUS[@]} > 0 )); do
        gpu="${FREE_GPUS[0]}"; FREE_GPUS=("${FREE_GPUS[@]:1}")
        launch "${JOBS[$NEXT]}" "$gpu"
        NEXT=$((NEXT + 1))
    done
    for pid in "${!PID_JOB[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            reap "$pid"
        fi
    done
    sleep 1
done

assemble_cfg() {
    local c="$1" s
    run_cmd python -m src.models.tft --config "$c" --ensemble --seeds "$SEEDS_CSV" ${SPLIT_ARGS[@]+"${SPLIT_ARGS[@]}"} || return 1
    for s in $SEEDS; do
        run_cmd python -m src.models.tft --config "$c" --seed "$s" --check-only ${SPLIT_ARGS[@]+"${SPLIT_ARGS[@]}"} || return 1
    done
    run_cmd python -m src.models.tft --config "$c" --ensemble --check-only ${SPLIT_ARGS[@]+"${SPLIT_ARGS[@]}"} || return 1
}

# ─── Ensamble + verificación por config ───────────────────────────────────────
ASSEMBLED=()
ENSEMBLE_FAILED=()
for c in "${CONFIGS[@]}"; do
    missing=""
    for s in $SEEDS; do
        for f in "${FAILED[@]:-}"; do
            if [[ "$f" == "${c}:${s}" ]]; then missing="${missing} s${s}"; fi
        done
    done
    if [[ -n "$missing" ]]; then
        echo " ⚠ Config ${c}: faltan semillas (${missing# }) — no se ensambla."
        continue
    fi
    echo "  → Ensamble Config ${c} (semillas ${SEEDS_CSV})..."
    if assemble_cfg "$c"; then
        ASSEMBLED+=("$c")
    else
        ENSEMBLE_FAILED+=("$c")
    fi
done

# ─── Resumen ──────────────────────────────────────────────────────────────────
print_summary() {
    local total="$(( $(date +%s) - START_ALL ))"
    echo ""
    echo "============================================================"
    echo " [$(date '+%Y-%m-%d %H:%M:%S')] Resumen TFT split=${SPLIT} (total ${total}s)"
    for job in "${JOBS[@]}"; do
        printf '   %s s%s  rc=%s  %ss\n' "${job%%:*}" "${job##*:}" "${JOB_RC[$job]:-?}" "${JOB_DUR[$job]:-?}"
        echo "tft_${SPLIT} ${job%%:*} s${job##*:} rc=${JOB_RC[$job]:-?} duracion_s=${JOB_DUR[$job]:-?}" >> "$MANIFEST"
    done
    echo "   Ensambladas: ${ASSEMBLED[*]:-ninguna}"
    echo "   Fallidos:    ${FAILED[*]:-ninguno}  Ensambles fallidos: ${ENSEMBLE_FAILED[*]:-ninguno}"
    echo "============================================================"
    echo "tft_${SPLIT} total_s=${total} fallidos=${FAILED[*]:-ninguno}" >> "$MANIFEST"
}

if (( ${#FAILED[@]} > 0 || ${#ENSEMBLE_FAILED[@]} > 0 )); then
    print_summary
    echo " ✗ Hubo fallos: se omiten los pasos posteriores (gate/test-report). Relanzar es seguro (idempotente)."
    exit 1
fi

# ─── Pasos finales por split ──────────────────────────────────────────────────
if [[ "$SPLIT" == "val" ]]; then
    echo "  → [GATE CRÍTICO] + bootstrap en validación..."
    run_cmd python -m src.models.run_dl gate
    if [[ "$DRY_RUN" != "1" ]]; then
        echo "  → Veredicto (results/tft_gate_val.json):"
        cat results/tft_gate_val.json
        echo ""
    fi
    echo "  Revisar el veredicto antes de lanzar el test:  make tft-test"
else
    echo "  → Baselines en test (LightGBM A/B reentrenado hasta 2015-12-31 + SeasonalNaive)..."
    run_cmd python -m src.models.run_test_baselines --allow-test ${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"}
    echo "  → Informe de test del TFT..."
    run_cmd python -m src.models.run_dl test-report ${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"}
fi

print_summary
exit 0

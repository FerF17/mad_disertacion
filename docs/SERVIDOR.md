# Guía de ejecución en el servidor universitario

Guía práctica para correr el pipeline completo (S1-S3) en un servidor de la
universidad y traer los resultados de vuelta al repo local. Ver
`docs/PROJECT_REFERENCE.md` §11 ("Presupuesto de cómputo") para el detalle de
tiempos y memoria medidos.

## Prerrequisitos del servidor

- **RAM ≥ 40 GB para S1-S3.** Pico medido sobre el M5 completo: 30,5 GB
  (LightGBM B/regression, 25.858.908 filas de train). La extrapolación previa
  de ~50-52 GB (y el requisito de ≥64 GB) quedó superada por la medición —
  ver H-17 en `docs/DECISIONS.md`.
- **16 cores** (o los que estén disponibles — el statsforecast usa `n_jobs`).
- **GPU: solo necesaria para S4** (TFT Config A vs B; Fases 1–4 hechas; Fase 5 ejecutada el 2026-10-08).
  **Confirmada (2026-10-04): NVIDIA H200, 141 GB HBM3e** (R03 mitigado). El
  pipeline de datos y los baselines S1-S3 corren en CPU.
- conda o mamba instalado.
- Credenciales FRED y Kaggle (ya no se usa Census — esa fuente fue removida
  del alcance del proyecto).

## Paso a paso

### 1. Conectarse y clonar el repo

```bash
ssh usuario@servidor.universidad.edu
mkdir -p ~/disertacion && cd ~/disertacion
git clone <URL-del-repositorio> mad_disertacion
cd mad_disertacion   # queda en ~/disertacion/mad_disertacion
```

### 2. Copiar el `.env`

Desde la máquina LOCAL (no en el servidor, para no escribir credenciales por SSH):

```bash
scp .env usuario@servidor.universidad.edu:~/disertacion/mad_disertacion/.env
```

Contenido mínimo necesario: `FRED_API_KEY`, `KAGGLE_USERNAME`, `KAGGLE_KEY`.
(No hace falta `CENSUS_API_KEY`: esa fuente ya no forma parte del proyecto.)

### 3. Preparar el entorno

```bash
bash scripts/server/setup_env.sh
```

Crea o actualiza el entorno conda `hierarchical-forecasting`, detecta GPU (si
la hay, imprime el comando exacto para reinstalar `torch` con soporte CUDA —
solo relevante para S4), verifica que `.env` tenga las credenciales
necesarias y reporta RAM/CPU con advertencia si la RAM es menor a 40 GB (ver
Prerrequisitos).

### 4. (Opcional) copiar `features_final/` en vez de reconstruirlo

Si ya se tiene `data/processed/features_final/` calculado en local (~2 GB) y
no cambió el código de features, es más rápido copiarlo que reconstruirlo:

```bash
# desde local:
scp -r data/processed/features_final usuario@servidor:~/disertacion/mad_disertacion/data/processed/
```

Reconstruirlo desde cero (paso 5, `make features-all`) también es rápido
(minutos) si ya se tienen las credenciales de Kaggle y FRED del paso 2.

### 5. Ejecutar el pipeline

**Opción A — `tmux` (recomendado en una SSH box sin SLURM):**

```bash
tmux new -s baseline
bash scripts/server/run_pipeline.sh all
# Ctrl+B, D para desconectar la sesión sin matar el proceso
```

**Opción B — `nohup`:**

```bash
nohup bash scripts/server/run_pipeline.sh all > logs/nohup_pipeline.out 2>&1 &
disown
```

**Opción C — SLURM (si el servidor lo usa):**

```bash
sbatch scripts/server/slurm_job.sbatch all
squeue -u $USER
```

Etapas disponibles (`STAGE=all|data|features|baselines|check`):

| Etapa | Target de make equivalente |
|---|---|
| `data` | `make data etl-all` |
| `features` | `make features-all features-check` |
| `baselines` | `make baselines-all baselines-check` |
| `check` | `make etl-check features-check baselines-check` |
| `all` | las tres primeras, en orden, + empaquetado automático |

También vía `make`:

```bash
make server-run STAGE=baselines
```

### 6. Monitorear el progreso

```bash
tail -f logs/baselines_<timestamp>.log
cat logs/run_manifest.txt   # inicio/fin/duración de cada etapa + commit + host
```

Con SLURM:

```bash
tail -f logs/slurm_<jobid>.out
```

### 7. Empaquetar los resultados

`all`/`baselines` ya lo hacen automáticamente al final. Para empaquetar manual
(o re-empaquetar):

```bash
bash scripts/server/pack_results.sh            # incluye mlruns/
bash scripts/server/pack_results.sh --no-mlruns  # omite mlruns/ (puede ser grande)
# o: make server-pack
```

Genera `server_results_<host>_<timestamp>.tar.gz` con `results/`, `logs/`,
`models/` (boosters de LightGBM), `data/processed/forecasts/` (pronósticos por
serie, ~80-90 MB por run de LightGBM; los necesita el bootstrap pareado, D-25)
y opcionalmente `mlruns/`. Archivos faltantes se omiten con advertencia, no
rompen el empaquetado.

> **Nota (H-18, resuelto 2026-10-04):** los pronósticos por serie viajan en el
> tarball. En dev se escriben en `data/processed/forecasts_dev/` y los boosters
> con sufijo `_dev`, así que no se pisan con los del run full.

### 8. Traer el tarball a la máquina local

`pack_results.sh` imprime el comando `scp` exacto al terminar. En general,
desde la máquina LOCAL:

```bash
scp usuario@servidor:~/disertacion/mad_disertacion/server_results_<host>_<timestamp>.tar.gz .
```

Los pronósticos por serie (H-18) ya vienen dentro del tarball; no hace falta
ningún `scp` adicional. Solo como recuperación del run del 3-oct (ya hecha), se
trajeron a mano con la ruta real del servidor:

```bash
scp -r fescobarv@172.28.230.10:/home/fescobarv/disertacion/mad_disertacion/data/processed/forecasts ./data/processed/
```

### 9. Importar en el repo local

```bash
make import-results TARBALL=server_results_<host>_<timestamp>.tar.gz
```

Extrae el tarball (`results/`, `models/`, `logs/`, `mlruns/` y
`data/processed/forecasts/`), corre
`python -m src.models.run_baselines --check-only` para verificar integridad,
y muestra los próximos pasos de `git add`.

### 10. Commitear

Solo estos artefactos de S3 son commiteables por defecto (excepciones ya
declaradas en `.gitignore`); `results/bootstrap_lgbm_val.json` se genera en
local con `make bootstrap-lgbm` (`--allow-mismatch B/tweedie`, ver H-19) y
también se commitea:

```bash
git add results/baseline_results.csv results/baseline_metrics.json results/shap_baseline_lgbm.csv results/bootstrap_lgbm_val.json
git commit -m "feat(S3): incorporar resultados baseline del servidor universitario"
```

`logs/` y `server_results_*.tar.gz` están en `.gitignore` y nunca se commitean.

## Duraciones (M5 completo): estimado vs. medido

Medido en el run del 2026-10-03 (host `4a57c1060526`, commit `e718a2f`,
`run_pipeline.sh all`); ver H-17 en `docs/DECISIONS.md`.

| Etapa | Estimado | Medido |
|---|---|---|
| `data` (M5 + FRED) | ~1 min de cómputo + descarga | 16 s (datos ya presentes) |
| `features` (feature engineering S2) | minutos | 78 s |
| SeasonalNaive (dentro de `baselines`) | ~0,65 h en 16 cores | 138,9 s (~5 s por origen) |
| LightGBM, entrenamiento por run (A/B/C tweedie + A/B regression) | ~5-10 min | 98-183 s |
| Etapa `baselines` completa (incluye SHAP) | ~1-1,5 h | 1.210 s (~20 min) |
| **Total `all`** | ~1-2 h | **~22 min** |

Picos de RAM medidos (LightGBM): A/tweedie 16,3 GB; B/tweedie 24,2 GB;
C/tweedie 19,3 GB; A/regression 21,1 GB; B/regression 30,5 GB;
reentrenamiento de B para SHAP 22,6 GB.

(AutoARIMA y el resto de modelos estadísticos fueron removidos del alcance;
sin ellos el tiempo estadístico baja de ~18,8 h a poco más de 2 min.)

## Troubleshooting

**OOM en la Config B de LightGBM** — el pico medido sobre el M5 completo es
30,5 GB (B/regression). Si el proceso muere por falta de memoria (nodo con
menos de ~40 GB): correr en un nodo con más RAM, o reducir los orígenes de validación de 13 a 4 (trimestrales), lo
que divide el costo por ~3,25 sin invalidar H₁ (el bootstrap pareado
remuestrea series, no ventanas). Esa palanca existe en `src/models/splits.py`
(`validation_windows`) — no se implementa aquí, solo se deja constancia.

**`nvidia-smi` no encontrado / GPU no detectada** — normal para S1-S3 (no
necesitan GPU). Solo importa para S4 (TFT).

**CUDA OOM en una sola GPU** (`torch.OutOfMemoryError` con poca memoria libre
aunque el run quepa en una H200) — mirar `nvidia-smi`: memoria ocupada sin
procesos visibles = otro usuario/contenedor (H-22). Excluir esa GPU con
`GPU_IDS` (p. ej. `GPU_IDS="0 1 3" make tft`) y relanzar (idempotente).

**git dentro de `tmux` falla (`ECONNREFUSED /tmp/vscode-git-*.sock` o
`Repository not found`)** — el `tmux` heredó `GIT_ASKPASS` de una conexión de
VS Code ya cerrada. Hacer el git desde una terminal nueva de VS Code o ejecutar
`unset GIT_ASKPASS VSCODE_GIT_ASKPASS_NODE VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_ASKPASS_EXTRA_ARGS VSCODE_GIT_IPC_HANDLE`.

**`.env` incompleto** — `setup_env.sh` avisa si faltan `FRED_API_KEY`,
`KAGGLE_USERNAME` o `KAGGLE_KEY`. Copiar el `.env` real desde local (paso 2).

**El servidor no tiene SLURM** — usar `tmux` o `nohup` con `run_pipeline.sh`
directamente (opciones A/B del paso 5). `slurm_job.sbatch` es opcional.

**El proceso se interrumpió a mitad de camino** — volver a ejecutar
`run_pipeline.sh` con la misma etapa: los targets de make son idempotentes
(verifican artefactos existentes antes de recomputar), así que el run se
retoma sin rehacer lo ya completado.

**RAM por debajo de 40 GB** — el pico medido es 30,5 GB, así que por debajo
de ~40 GB hay riesgo de OOM. `setup_env.sh` mide la RAM con `free -g` y
advierte por debajo de 40 GB. Pedir un nodo distinto o aplicar
la palanca de validación de arriba.

**`execvpe(/bin/bash) failed` al correr `make server-run` en Windows** —
`server-run` está pensado para ejecutarse **en el servidor**, no en la PC
local. En Windows, `make` invoca `bash` y el sistema resuelve el `bash.exe` de
WSL (`C:\Windows\System32\bash.exe`), que falla con ese error. En local, el
equivalente es `make baselines-check` (o `etl-check` / `features-check`). Si
hace falta bash en Windows, anteponer Git Bash al PATH en PowerShell:
`$env:PATH = "C:\Program Files\Git\bin;" + $env:PATH`. `make import-results`
sí es un target para correr en local.

**Importar en Windows: `make import-results` desde PowerShell invoca el bash
de WSL (falla si WSL está roto: `execvpe(/bin/bash)`)** — usar Git Bash:
`source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate hierarchical-forecasting && bash scripts/import_results.sh <tarball>`.

**Tras importar, `git status` muestra `results/` modificados solo por finales
de línea LF/CRLF** — comprobar con `git diff --ignore-cr-at-eol --stat` y, si
no hay diferencias reales, restaurar con `git checkout -- results/`.

**Transferencias grandes: el Download de VS Code puede truncar el tarball
(`gzip: unexpected end of file`)** — usar `scp usuario@host:/ruta/absoluta/... .`
(sin `< >`) y comparar `sha256sum` (servidor) con `Get-FileHash -Algorithm
SHA256` (PowerShell) o `sha256sum` (Git Bash) en local.

**Verificar que el tarball sea el reciente** — `ls -lht
server_results_*.tar.gz` (el más nuevo arriba) y `tar -tzf <tarball> | grep -c
_test.parquet` debe dar 13.

### Fase 4 — HPO del TFT con Optuna (4 GPU)

> **Estado (2026-10-05):** la Fase 4 ya corrió (35 trials, ~25 min, ganador
> 128 / 5,59e-4 / 0,042 / 168; ver H-21 en `docs/DECISIONS.md`) y sus salidas
> están en `results/tuning/`. No hace falta relanzar `make tft-tune` salvo
> que se quiera repetir el estudio. La Fase 5 (runs finales) ya corrió el 2026-10-08 (ver más abajo).

`src/models/tune_tft.py` busca hiperparámetros del TFT sobre FOODS_3
(`dev=True`), solo Config. A (los ganadores se congelan para A y B, D-26): 32
trials de 1.500 pasos repartidos en 4 workers, uno por GPU, sobre un journal
compartido de Optuna (`results/tuning/tft_A_dev.journal`). Espacio:
`hidden_size` {32, 64, 128}, `learning_rate` log [1e-4, 3e-3], `dropout`
[0, 0,3], `input_size` {56, 112, 168}; `windows_batch_size` fijo en 1.024 (D-27).

```bash
# 0) Una sola vez: el subset de desarrollo (FOODS_3) debe existir.
make etl-m5-dev feature-store-dev features-dev

# 1) HPO: 4 workers (CUDA_VISIBLE_DEVICES=0..3) + resumen automático.
tmux new -s tft_tune
make tft-tune                 # = bash scripts/server/tune_tft.sh ; N_GPUS=2 make tft-tune
# Logs: logs/tft_tune_worker{0..3}.log

# 2) Solo el resumen (JSON de mejores parámetros, CSV de trials y figuras).
make tft-tune-summary
```

Es seguro relanzar: el journal se reanuda y los workers salen si ya hay 32
trials terminados. Salidas: `results/tuning/tft_best_params.json` (los 5
hiperparámetros + metadatos), `results/tuning/tft_trials.csv`,
`figures/tft_tuning_history.png` y `figures/tft_tuning_param_importances.png`
(`make server-pack` las incluye). Con ese JSON presente, `src.models.tft`
(`make tft`, `make tft-dev`) aplica los valores tuneados por igual a A y B y lo
anuncia en el log. Smoke local en CPU (sin tocar el journal real):

```bash
python -m src.models.tune_tft --worker --worker-id 0 --n-trials-total 2 \
    --max-steps 20 --journal-path /tmp/smoke.journal --study-name smoke
python -m src.models.tune_tft --summarize --journal-path /tmp/smoke.journal \
    --study-name smoke --output-dir /tmp/smoke_out
```

## S4 (TFT) — Fase 5: runs finales, gate y test único

Implementada el 2026-10-05 (D-28 en `docs/DECISIONS.md`); validación ejecutada
el 2026-10-08 ([GATE CRÍTICO] NO CUMPLE, H-22) y test ejecutado el mismo día (H₁ rechazada: B +24,4% peor que A, H-23). **El test 2016 está consumido (D-21): no relanzar `make tft-test` sin `FORCE=1` ni una decisión explícita.** Requisitos: GPU CUDA con `torch` reinstalado con
soporte CUDA (comando que imprime `setup_env.sh` / `environment.yml`) y
`nvidia-smi` funcional (NVIDIA H200, R03 mitigado). Verificación (esperado:
`True NVIDIA H200`):

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Cada run usa ~83 GB de GPU (1 por H200) y ~37,5 GB de RAM (~50 GB en test,
panel hasta 2015). El contenedor tiene 128 GB de RAM exactos, así que el
paralelismo por defecto es `MAX_PARALLEL=3` en val y 2 en test, aunque haya 4
GPU; no subirlo a 4. Coste: val ≈ ≤3 h de pared (2 tandas); test ≈ ≤4,2 h
(3 tandas).

Variable `GPU_IDS` (opcional, ids físicos separados por espacios): usa solo
esas GPU, p. ej. `GPU_IDS="0 1 3" make tft` (los primeros `MAX_PARALLEL`
ids; vacío = GPU 0..N-1, el comportamiento por defecto). Sirve para excluir
una GPU ocupada por un proceso ajeno (H-22). En val, 3 runs de B simultáneos
pican ~123 GB de RAM de 128 GB: para relanzar la validación completa usar
`MAX_PARALLEL=2`.

Secuencia operativa:

```bash
# 1) Actualizar y verificar recursos.
git pull
free -g          # ~128 GB totales; nvidia-smi: 4 x H200 libres

# 2) (Opcional, recomendado) smoke de test del TFT antes de la cola; luego
#    borrar sus artefactos (o relanzar el test con FORCE=1 / --force).
python -m src.models.tft --config B --seed 1 --split test --allow-test --max-steps 5

# 3) Validación: cola B s1-3 y A s1-3, ensambles, check-only y gate.
tmux new -s tft
make tft         # o: bash scripts/server/run_pipeline.sh tft
                 # DRY_RUN=1 make tft  -> solo imprime/simula la cola

# 4) Revisar el gate y el pico de RAM real (el test no se lanza solo).
cat results/tft_gate_val.json
grep "pico RAM" logs/tft_val_*.log

# 5) Test único (D-21). MAX_PARALLEL=3 solo si el pico de RAM medido lo permite.
make tft-test    # o: bash scripts/server/run_pipeline.sh tft-test
                 # MAX_PARALLEL=3 make tft-test

# 6) Empaquetar (PACK_MODELS=0 si no se quieren los modelos).
bash scripts/server/pack_results.sh
```

Notas: `DRY_RUN=1` también funciona con `tft-test` para probar la cola sin
python ni chequeos de conda/torch/RAM. Si el gate NO CUMPLE, se trata como en
D-24 (*null finding*) y se sigue a test sin cambiar covariables, pendiente de
validación del director. `make tft-test` y `run_tft.sh test` se niegan a
correr si existe `results/test_results.csv` (centinela D-21) salvo con
`FORCE=1`. Salidas: `results/dl_results.csv`, `tft_gate_val.json`,
`bootstrap_tft_val.json`, `baseline_results_test.csv`, `test_results.csv`,
`bootstrap_tft_test.json` y `data/processed/forecasts/*_test.parquet`.

## S5 — Reconciliación jerárquica (D-30) y sensibilidad H-25

Diseño preregistrado en D-30 (`docs/DECISIONS.md`). Todo lo pesado corre aquí;
en local solo hay humo (`make reconcile-dev`, `FOODS_3`, no reportable).

**Requisitos en el servidor** (ya presentes tras S3/S4): los pronósticos
oficiales en `data/processed/forecasts/` (`lgbm_{A,B}_tweedie_{val,test}`,
`tft_{A,B}_{val,test}`), `data/processed/m5_long/`,
`results/wrmsse_weights.parquet` y, para H-25, los modelos TFT guardados en
`models/tft_{A,B}_s{1,2,3}[_test]`.

| Paso | Recurso | Estimado previo (los tiempos medidos están abajo) | Salidas |
|---|---|---|---|
| Bases AutoETS de val (`make reconcile-ets`) | CPU, `N_JOBS=16`, RAM baja | 40–55 min (13 orígenes × 12.350 series) | `data/processed/forecasts/ets_levels_val.parquet` |
| Reconciliación de val (`make reconcile`) | 1 CPU, ~10–20 GB de RAM | ~40 min (incluye ETS si falta) | `forecasts/reconciled/`, `results/reconciliation_val.csv`, `results/bootstrap_reconciliation_val.json`, heatmap |
| Test de S5 (`make reconcile-test`) | ídem | ETS 15–20 min + ~20 min | `results/reconciliation_test.csv` (**centinela**), `bootstrap_reconciliation_test.json` |
| H-25 en val (`make tft-h25`) | 1 GPU | ~12–15 min | `forecasts/h25/`, `results/h25_sensitivity_val.csv`, `h25_bootstrap_val.json` |
| H-25 en test (`make tft-h25-test`) | 1 GPU | ~6–8 min (medido: ~6 min en total, ver abajo) | `results/h25_sensitivity_test.csv` (**centinela propio**), `results/h25_bootstrap_test.json` |

**Ejecutado el 2026-10-12** (commit `37c90cb`; resultados en H-27 y H-28):

| Paso | Estado | Tiempo medido |
|---|---|---|
| `make reconcile` (val) | Hecho; `reconcile-check` rc = 0 | 2.677 s en total; AutoETS 1.785 s (12.350 series × 13 orígenes); reconciliar y evaluar 13–94 s por modelo y estrategia (MinT-OLS la más cara) |
| `make reconcile-test` | Hecho (una sola vez); centinela `results/reconciliation_test.csv` creado | 1.213 s en total; AutoETS 854 s (× 5 orígenes); 5–37 s por modelo y estrategia |
| Notebook 07 | Ejecutado en el servidor | (sin medir aquí) |
| `make tft-h25` (val) | Hecho; 12 modelos repredichos con `input_size=168` | ~150 s por modelo en la predicción de las 13 ventanas (p. ej. `[B s3] predicción H-25 en 148.5s`) |
| `make tft-h25-test` | **Ejecutado el 2026-10-14** (03:07–03:13 UTC, commit `9759b0b`, una sola vez); centinela `results/h25_sensitivity_test.csv` creado; resultado en H-28 (Test 2016) | 26–33 s por modelo A y 63–71 s por modelo B (predicción con 168 días) |

**No volver a correr `make reconcile-test` ni `make tft-h25-test`:** los
centinelas existen y repetirlos rompe la evaluación única (solo con `FORCE=1` y
una decisión explícita). `make tft-h25-test` se corrió una sola vez bajo D-31,
con la lectura preregistrada del punto 3 (análisis de robustez; el veredicto de
H₁ es el de H-23): brecha A/B +6,3%, IC 95% [+0,036; +0,047], el rechazo de H₁
es robusto al defecto. La corrección de `predict_windows` en `src/` ya está
aplicada (commit `9759b0b`) y solo afecta a runs futuros; para reproducir
H-22/H-23 usar los commits `facc77c` (val) y `cd4253d` (test).

> **Enmienda D-32 (13-oct-2026, aceptada por el director):** se retira la API REST (S6) y RQ2/H₂; este
> documento no cubre serving. Los tiempos medidos aquí son la evidencia
> documental de reproducibilidad (no se mide T_rep nuevo).

```bash
tmux new -s s5
conda activate hierarchical-forecasting
git pull

# 1) Validación (reanudable: ETS guarda un parcial por origen).
N_JOBS=16 make reconcile            # = bash scripts/server/run_reconcile.sh val
make reconcile-check

# 2) Revisar results/reconciliation_val.csv (elección de estrategia en val, D-30)
#    ANTES del test. Test único de S5 (centinela; no toca results/test_results.csv):
N_JOBS=16 make reconcile-test

# 3) Sensibilidad H-25 (independiente de 1-2; una GPU libre, ver nvidia-smi):
GPU_IDS="0" make tft-h25
# GPU_IDS="0" make tft-h25-test     # YA EJECUTADO (2026-10-14, centinela existe): no repetir

# 4) Notebook 07 (después de 04 y 05; CPU, ~30–45 min):
jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=10800 notebooks/07_reconciliation.ipynb

# 5) Empaquetar y traer al local (pasos 7–9). Los artefactos de S5 y H-25 ya
#    están en pack_results.sh.
make server-pack
```

Notas:

- `FORCE=1` recalcula los artefactos y permite repetir un test con centinela.
  Úsalo solo con una decisión explícita, porque repetir el test rompe la
  evaluación única.
- `DRY_RUN=1 bash scripts/server/run_reconcile.sh val` imprime los comandos
  sin ejecutar nada.
- Logs: `logs/reconcile_*.log` y `logs/tft_h25_{split}.log`.
- BU tiene que reproducir los WRMSSE oficiales (assert < 1e-9). Si falla, el
  run aborta antes de escribir resultados: revisa que los pronósticos
  oficiales sean los importados de S3/S4.

## Notebooks de documentación (01, 04, 04b, 05, 06, 07)

Política D-29 (revisada el 2026-10-10) en `docs/DECISIONS.md`. Hay tres tipos:

- **`01`: prototipo del ETL de S1 sobre el M5 completo** (añadido el
  2026-10-15). Replica celda a celda `src/data/*` (verificación de crudos,
  contratos, `m5_long`, `fred_daily` sin look-ahead, `feature_store` y auditoría
  de calidad), sin importar `src.data` salvo la celda opcional
  `NB_CROSSCHECK=1`. Escribe **solo** en `results/notebooks_dev/01/` (~400 MB) y
  compara partición por partición contra `data/processed/{m5_long,feature_store,fred_daily.parquet}`
  si existen (solo lectura). `NB01_SUBSET=FOODS_3` lo corre sobre el subset dev.

- **`04`, `05`, `06`, `07`: autocontenidos sobre el subset dev `FOODS_3`** (8.230
  series). Cada celda escribe el proceso paso a paso desde el dato crudo; no
  importan `src.data/features/models/evaluation` (solo constantes de
  `src/config.py`). Escriben **solo** en `results/notebooks_dev/{04,05,06,07}/`.
- **`04b`: lee artefactos del run full** (`results/`, opcionalmente
  `data/processed/forecasts/`) y sirve de contraste; no cambia.

**Datos de entrada que necesitan `04`/`05`/`06`/`07`:** únicamente
`data/raw/m5/{sales_train_evaluation.csv, calendar.csv, sell_prices.csv}` y
`data/raw/fred/fred_all_series.csv` (los deja `make data`). **No** necesitan
`features_final*`, `feature_store*`, `m5_long*`, `mlruns/`, boosters,
el journal de Optuna ni pronósticos importados. `06` y `07` necesitan además los
pronósticos que escriben `04` y `05` en `results/notebooks_dev/`, así que el
orden es **04 → 05 → 06/07**.

| Notebook | Recurso | Estimado (sin medir) | Qué hace |
|---|---|---|---|
| `01` | CPU (~10–15 GB RAM) | 3–6 min | ETL de S1 sobre el M5 completo: MD5 de los crudos, contratos pandera, ancho → largo por tienda, FRED diario con rezago de 1 mes, feature store, auditoría de calidad y contraste con los artefactos oficiales |
| `04` | CPU (16 hilos, ~16–24 GB RAM) | 15–30 min | ETL, macro con rezago, features, selección MI (Config. C), SeasonalNaive, LightGBM A/B/C (+ A/B regression), WRMSSE, gate, bootstrap, test único |
| `05` | 1 GPU (funciona en CPU como smoke) | **~90 min medidos** en H200 (2026-10-11: validación 43,5 + test 42,3 + mini-HPO 1,8 min; B ~640 s de fit por semilla frente a ~170 s de A) | Dataset Nixtla A/B, mini-HPO Optuna (6 trials), TFT A/B × 3 semillas en val y test (600 pasos, HP de H-21), gate y H₁ |
| `06` | CPU | 2–5 min | Rangos macro (reproduce H-24) y sesgo por nivel sobre los pronósticos de 04/05 |
| `07` | CPU (16 hilos) | 30–45 min | Reconciliación de S5 (D-30) sobre `FOODS_3`: bases AutoETS L1–L11, Base/BU/TD/TD_avg/MinT-OLS/WLS de los pronósticos de 04/05, bootstrap y heatmap |

```bash
tmux new -s notebooks
conda activate hierarchical-forecasting
git pull
python -c "import torch; print(torch.cuda.is_available())"   # 05 usa GPU si está

# 01 (independiente; ETL de S1, compara contra data/processed/ si existe):
jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=3600 notebooks/01_etl_pipeline.ipynb

# Orden obligatorio 04 -> 05 -> 06/07; salidas guardadas en el propio .ipynb.
jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=7200 notebooks/04_baseline_experiments.ipynb
CUDA_VISIBLE_DEVICES=0 jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=10800 notebooks/05_dl_experiments.ipynb
jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=3600 notebooks/06_macro_shift_diagnostic.ipynb
jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=10800 notebooks/07_reconciliation.ipynb

# 04b (contraste con el run full; lee artefactos):
jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=3600 notebooks/04b_baseline_full_results.ipynb

# Verificación cruzada opcional contra src/ (celda final de cada notebook):
NB_CROSSCHECK=1 jupyter nbconvert --to notebook --execute --inplace   --ExecutePreprocessor.timeout=7200 notebooks/04_baseline_experiments.ipynb
```

**Parámetros.** Cada notebook tiene una celda de parámetros al inicio
(`SEED`, `MAX_STEPS`, `N_TRIALS`, `SEEDS`, `LGBM_ES_MODE`, `RUN_TEST`,
`USE_REPO_HPARAMS`, …). Para cambiarlos sin editar, usar papermill o editar
la celda antes de ejecutar. Sin GPU, `05` activa solo un perfil de humo (1
semilla, 30 pasos, 500 series, salidas en `results/notebooks_dev/05_smoke/`)
que **no es reportable**.

**Notas.** El WRMSSE de `04`/`05`/`06` usa la jerarquía propia de `FOODS_3`
y no es comparable en nivel absoluto con el run full ni con el 0,2847 del
ensayo dev anterior (que usaba pesos del M5 completo); la tabla "dev vs full"
de cada notebook lo explica. `04` no tiene centinela de test: re-ejecutarlo
repite la evaluación en test del subset (es dev; `RUN_TEST=False` la omite).
Si `05` da CUDA OOM en `predict` con la Config. B, bajar
`inference_windows_batch_size` en `FIXED_PARAMS` a 1.024.

**Qué commitear:** solo los `.ipynb` con salidas. `results/notebooks_dev/`
queda ignorado por `results/*` (pronósticos, tablas y figuras del subset; se
regeneran). **No** commitear `mlruns/`, el journal de Optuna ni los tarballs.
El diagnóstico full de H-24 (`results/macro_shift_*`, versionado) se regenera
aparte con `python -m src.evaluation.macro_shift [--force]` (~3 min); `06`
ya no lo lee.

**Traer los `.ipynb` al local:** tras commitear y hacer push desde el
servidor, `git pull` en local; alternativa, `scp
usuario@host:~/disertacion/mad_disertacion/notebooks/<nb>.ipynb notebooks/`.

**Troubleshooting de notebooks.**

- **`RuntimeError: Kernel died before replying to kernel_info` (resuelto el
  2026-10-10).** El contenedor del servidor trae una config de sistema de
  IPython heredada de una imagen de Colab (`/etc/ipython/ipython_config.py`:
  `c.IPKernelApp.kernel_class = 'google.colab._kernel.Kernel'` y la extensión
  `google.colab`). IPython siempre lee `/etc/ipython` en Linux y el kernel muere
  al no encontrar `google.colab`. Arreglo sin tocar `/etc`: un lanzador que
  vacía `IPython.core.application.SYSTEM_CONFIG_DIRS` antes de arrancar el
  kernel, instalado en el kernelspec `python3` **del entorno** (en conda, Jupyter
  prioriza el kernelspec del entorno sobre el de `~/.local`):

  ```bash
  KS=$CONDA_PREFIX/share/jupyter/kernels/python3
  cat > "$KS/launch_clean.py" <<'EOF'
  import IPython.core.application as _app
  _app.SYSTEM_CONFIG_DIRS[:] = []   # ignora /etc/ipython (config de Colab)
  from ipykernel import kernelapp
  kernelapp.launch_new_instance()
  EOF
  python - "$KS/kernel.json" <<'EOF'
  import json, sys
  p = sys.argv[1]; k = json.load(open(p))
  k["argv"] = [sys.executable, "{resource_dir}/launch_clean.py", "-f", "{connection_file}"]
  json.dump(k, open(p, "w"), indent=1)
  EOF
  ```

  Diagnóstico: `python -m ipykernel_launcher -f /tmp/k.json` muestra el error
  real (`'google.colab._kernel.Kernel' could not be imported`). La prueba del
  lanzador (`python "$KS/launch_clean.py" -f /tmp/k.json`) queda esperando en
  primer plano; se sale con Ctrl-\ (Ctrl-C no funciona). Reinstalar el entorno
  o `ipykernel` reescribe `kernel.json`: repetir el arreglo.

- En Windows local `jupyter nbconvert` puede fallar al importar `tornado` con
  `ssl.SSLError: ASN1 NOT_ENOUGH_DATA` (almacén de certificados de Windows).
  No afecta al servidor. Alternativas: ejecutar con `nbclient` desde Python o
  abrir el notebook en VS Code.
- `05` ya no usa MLflow: las curvas `val_loss` salen de
  `valid_trajectories` del propio modelo entrenado en el notebook.
- Si `06` falla al inicio con `FileNotFoundError`, falta ejecutar antes `04`
  o `05` (el mensaje nombra el parquet y el notebook que lo produce).

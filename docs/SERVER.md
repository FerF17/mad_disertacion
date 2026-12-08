# Anexo operativo: ejecución en un servidor con GPU

Guía para reproducir las corridas completas sobre el M5 en un servidor con
GPU. Todos los targets de `make` y los scripts de `scripts/server/` son
idempotentes: si el proceso se interrumpe, se relanza el mismo comando y se
retoma sin rehacer lo ya completado.

> Para reproducir exactamente los pronósticos de validación y test del TFT
> reportados, usar los commits `facc77c` (val) y `cd4253d` (test); el código
> actual incluye la corrección de `predict_windows`.

## 1. Prerrequisitos

| Recurso | Requisito |
|---|---|
| RAM (datos + LightGBM) | >= 40 GB (pico medido: 30,5 GB, LightGBM B/regression sobre 25.858.908 filas de train) |
| RAM (TFT) | ~37,5 GB por run en validación, ~50 GB en test (el panel llega hasta 2015) |
| GPU (TFT) | ~83 GB por run (una GPU por run); `nvidia-smi` funcional |
| CPU | 16 cores (AutoETS y statsforecast usan `n_jobs`) |
| Software | conda o mamba |
| Credenciales | `FRED_API_KEY`, `KAGGLE_USERNAME`, `KAGGLE_KEY` en `.env` |

Hardware de referencia: 4 x NVIDIA H200 de 141 GB en un contenedor con 128 GB
de RAM. Con esa RAM el paralelismo por defecto es `MAX_PARALLEL=3` en
validación y `MAX_PARALLEL=2` en test, aunque haya 4 GPU; no subirlo a 4. Con
3 runs de B simultáneos en validación el pico llega a ~123 GB de 128 GB; para
relanzar la validación completa usar `MAX_PARALLEL=2`.

La etapa de datos, los baselines y la reconciliación (salvo H-25) corren en
CPU; la GPU solo es necesaria para el TFT.

## 2. Preparación

```bash
ssh usuario@servidor
mkdir -p ~/disertacion && cd ~/disertacion
git clone <URL-del-repositorio> mad_disertacion
cd mad_disertacion
```

Copiar el `.env` desde la máquina local (así las credenciales no se escriben
por SSH):

```bash
scp .env usuario@servidor:~/disertacion/mad_disertacion/.env
```

Crear o actualizar el entorno (`make server-setup` es equivalente):

```bash
bash scripts/server/setup_env.sh
```

El script crea el entorno conda `hierarchical-forecasting`, detecta GPU e
imprime el comando exacto para reinstalar `torch` con soporte CUDA, verifica
las credenciales del `.env` y mide RAM/CPU (avisa si la RAM es < 40 GB).
Ejecutar el comando de `torch` que imprime y verificar:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# esperado: True NVIDIA H200
```

Opciones para dejar corriendo procesos largos (una sola vez para todas las
etapas):

```bash
tmux new -s m5                  # recomendado; Ctrl+B, D para desconectar
mkdir -p logs && nohup bash scripts/server/run_pipeline.sh all > logs/nohup_pipeline.out 2>&1 & disown
sbatch scripts/server/slurm_job.sbatch all     # si el servidor usa SLURM
```

Monitoreo: `tail -f logs/<etapa>_<timestamp>.log` y `cat logs/run_manifest.txt`
(inicio, fin, duración, commit y host de cada etapa).

## 3. Ejecución en orden

### 3.1 Datos, ETL y features

```bash
make server-run STAGE=data        # = make data etl-all
make server-run STAGE=features    # = make features-all features-check
```

`STAGE` acepta `all|data|features|baselines|tft|tft-test|check`. `all` encadena
`data`, `features`, `baselines`, `tft` (validación) y el empaquetado; no
incluye `tft-test`. Si ya existe `data/processed/features_final/` (~2 GB) y el
código de features no cambió, se puede copiar con `scp -r` en vez de
reconstruirlo (reconstruirlo tarda minutos).

### 3.2 Baselines (SeasonalNaive + LightGBM A/B/C + SHAP)

```bash
make server-run STAGE=baselines   # = make baselines-all baselines-check
```

Entrena SeasonalNaive y LightGBM A/B/C (tweedie) más A/B (regression), evalúa
validación y test y calcula SHAP de la Config. B. Salidas:
`results/baseline_results.csv`, `results/baseline_metrics.json`,
`results/shap_baseline_lgbm.csv`, pronósticos en
`data/processed/forecasts/` y boosters en `models/`. El bootstrap pareado de
LightGBM se corre después en local con `make bootstrap-lgbm`
(`results/bootstrap_lgbm_val.json`).

### 3.3 HPO del TFT (Optuna)

Requiere el subset de desarrollo (FOODS_3):

```bash
make etl-m5-dev feature-store-dev features-dev
make tft-tune              # 4 workers (1 por GPU); N_GPUS=2 make tft-tune
make tft-tune-summary      # solo el resumen
```

Busca hiperparámetros del TFT sobre FOODS_3, solo Config. A: 32 trials de
tope (los 4 workers lo sobrepasan: el estudio cerró con 35, 21 completos y 14
podados) de 1.500 pasos sobre un journal compartido de Optuna
(`results/tuning/tft_A_dev.journal`). Espacio: `hidden_size` {32, 64, 128},
`learning_rate` log [1e-4, 3e-3], `dropout` [0, 0,3], `input_size` {56, 112,
168}; `windows_batch_size` fijo en 1.024. Es seguro relanzar: el journal se
reanuda. Salidas: `results/tuning/tft_best_params.json`,
`results/tuning/tft_trials.csv`, `figures/tft_tuning_history.png` y
`figures/tft_tuning_param_importances.png`. Con el JSON presente, `make tft`
aplica los valores por igual a A y B. Logs: `logs/tft_tune_worker{0..3}.log`.

### 3.4 TFT en validación y gate

```bash
git pull
free -g; nvidia-smi
make tft                   # B y A, semillas 1-3, ensambles, check-only y gate
                           # DRY_RUN=1 make tft  -> solo simula la cola
cat results/tft_gate_val.json
grep "pico RAM" logs/tft_val_*.log
```

Variables útiles: `N_GPUS`, `MAX_PARALLEL`, `TFT_SEEDS` (por defecto `1 2 3`; la lee solo el Makefile, así que con
`run_pipeline.sh STAGE=tft` o `run_tft.sh` directo se usa `SEEDS`),
`FORCE` y `GPU_IDS` (ids físicos separados por espacios, p. ej.
`GPU_IDS="0 1 3" make tft`, para excluir una GPU ocupada por un proceso
ajeno). Salidas: `results/dl_results.csv`, `results/tft_gate_val.json`,
`results/bootstrap_tft_val.json` y los pronósticos `tft_{A,B}_val`.

### 3.5 TFT en test (evaluación única)

Solo tras revisar el gate (ver la advertencia de la sección 4):

```bash
make tft-test              # MAX_PARALLEL=3 make tft-test solo si el pico de RAM lo permite
```

Salidas: `results/baseline_results_test.csv`, `results/test_results.csv`
(centinela), `results/bootstrap_tft_test.json` y
`data/processed/forecasts/*_test.parquet`. Un smoke opcional previo
(`python -m src.models.tft --config B --seed 1 --split test --allow-test
--max-steps 5`) obliga a borrar luego sus artefactos o a relanzar con
`FORCE=1`.

### 3.6 Reconciliación jerárquica

```bash
N_JOBS=16 make reconcile           # validación; reanudable (AutoETS guarda un parcial por origen)
make reconcile-check
N_JOBS=16 make reconcile-test      # test, evaluación única (ver sección 4)
```

Entradas requeridas: pronósticos oficiales `lgbm_{A,B}_tweedie_{val,test}` y
`tft_{A,B}_{val,test}` en `data/processed/forecasts/`, `data/processed/m5_long/`
y `results/wrmsse_weights.parquet`. Bases AutoETS (`make reconcile-ets`,
`make reconcile-ets-test`) se generan solas si faltan. Estrategias: Base, BU,
TD, TD_avg, MinT-OLS y WLS. BU debe reproducir los WRMSSE oficiales (aserción
< 1e-9); si falla, el run aborta antes de escribir resultados. Salidas:
`data/processed/forecasts/reconciled/`, `results/reconciliation_val.csv`,
`results/bootstrap_reconciliation_val.json`, `results/reconciliation_test.csv`
(centinela) y `results/bootstrap_reconciliation_test.json`. Logs:
`logs/reconcile_*.log`. `make reconcile-dev` es un humo local sobre FOODS_3 (no
reportable).

### 3.7 Sensibilidad input_size=168

Re-predice los modelos TFT ya guardados (`models/tft_{A,B}_s{1,2,3}[_test]`)
con `input_size=168`; no reentrena ni sustituye a los pronósticos oficiales.
Usa una sola GPU libre.

```bash
GPU_IDS="0" make tft-h25          # validación
GPU_IDS="0" make tft-h25-test     # test, evaluación única (ver sección 4)
```

Salidas: `data/processed/forecasts/h25/`, `results/h25_sensitivity_val.csv`,
`results/h25_bootstrap_val.json`, `results/h25_sensitivity_test.csv`
(centinela) y `results/h25_bootstrap_test.json`. Log:
`logs/tft_h25_{split}.log`.

## 4. Advertencia: centinelas de evaluación única en test

> **ATENCIÓN.** El conjunto de test se evalúa una sola vez. Estos archivos
> actúan como centinelas:
>
> - `results/test_results.csv` (`make tft-test`)
> - `results/reconciliation_test.csv` (`make reconcile-test`)
> - `results/h25_sensitivity_test.csv` (`make tft-h25-test`)
>
> Si existen, los targets correspondientes se niegan a correr salvo con
> `FORCE=1`. Repetir el test con `FORCE=1` rompe el protocolo de evaluación
> única de los resultados reportados; hacerlo solo con una decisión explícita.
> Para reproducir los números del manuscrito basta con leer los artefactos ya
> generados.

## 5. Notebooks ejecutados en el servidor

Cada notebook guarda sus salidas en el propio `.ipynb`. Hay tres tipos:

- `01`: prototipo del ETL de S1 sobre el M5 completo. Replica celda a celda
  `src/data/*`, escribe solo en `results/notebooks_dev/01/` y compara contra
  `data/processed/` si existe (solo lectura). `NB01_SUBSET=FOODS_3` lo corre
  sobre el subset dev.
- `04`, `05`, `06`, `07`: autocontenidos sobre el subset dev `FOODS_3` (8.230
  series). Solo importan constantes de `src/config.py` y escriben en
  `results/notebooks_dev/{04,05,06,07}/`. Necesitan únicamente
  `data/raw/m5/{sales_train_evaluation,calendar,sell_prices}.csv` y
  `data/raw/fred/fred_all_series.csv` (los deja `make data`). `06` y `07`
  consumen los pronósticos de `04` y `05`: orden obligatorio 04 -> 05 -> 06/07.
- `04b`: lee artefactos del run full (`results/`, opcionalmente
  `data/processed/forecasts/`) como contraste.
- `08`: anexo de resultados oficiales. Solo lee archivos de `results/`
  (baselines, test, dl, gate, bootstraps, reconciliación, macro_shift, SHAP);
  no entrena, no lee `data/` ni importa `src/`. Se ejecuta en segundos, por
  tanto sirve también en local, siempre que `results/` esté completo.

| Notebook | Recurso | Tiempo |
|---|---|---|
| `01` | CPU (~10-15 GB RAM) | 3-6 min (estimado) |
| `04` | CPU, 16 hilos (~16-24 GB RAM) | 15-30 min (estimado) |
| `05` | 1 GPU (en CPU solo humo, no reportable) | ~90 min medidos en H200 |
| `06` | CPU | 2-5 min (estimado) |
| `07` | CPU, 16 hilos | 30-45 min (estimado) |
| `04b` | CPU | pocos minutos |
| `08` | CPU | segundos |

```bash
conda activate hierarchical-forecasting
python -c "import torch; print(torch.cuda.is_available())"   # 05 usa GPU si está

jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600  notebooks/01_etl_pipeline.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200  notebooks/04_baseline_experiments.ipynb
CUDA_VISIBLE_DEVICES=0 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=10800 notebooks/05_dl_experiments.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600  notebooks/06_macro_shift_diagnostic.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=10800 notebooks/07_reconciliation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600  notebooks/04b_baseline_full_results.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/08_final_results.ipynb
```

Cada notebook tiene una celda de parámetros al inicio (`SEED`, `MAX_STEPS`,
`N_TRIALS`, `SEEDS`, `RUN_TEST`, ...); cambiarlos con papermill o editando la
celda. Sin GPU, `05` activa solo un perfil de humo (1 semilla, 30 pasos, 500
series) que no es reportable. `NB_CROSSCHECK=1` activa una celda final de
verificación cruzada contra `src/`. El WRMSSE de `04`/`05`/`06` usa la
jerarquía propia de `FOODS_3`: no es comparable en nivel absoluto con el run
full. `04` no tiene centinela de test: re-ejecutarlo repite la evaluación del
subset (`RUN_TEST=False` la omite). Si `05` da CUDA OOM en `predict` con la
Config. B, bajar `inference_windows_batch_size` en `FIXED_PARAMS` a 1.024.

## 6. Empaquetado e importación

En el servidor (`run_pipeline.sh all` y `baselines` ya lo hacen al final):

```bash
make server-pack                                   # o: bash scripts/server/pack_results.sh
bash scripts/server/pack_results.sh --no-mlruns    # omite mlruns/ (puede ser grande)
PACK_MODELS=0 bash scripts/server/pack_results.sh  # sin models/
```

Genera `server_results_<host>_<timestamp>.tar.gz`. No copia `results/` entero:
empaqueta una lista fija de artefactos (`baseline_results.csv`,
`baseline_metrics.json`, `shap_baseline_lgbm.csv`, `wrmsse_weights.parquet`,
`data_quality_report.html`, `dl_results.csv`, `tft_gate_val.json`,
`test_results.csv`, `baseline_results_test.csv` y tres figuras de HPO y
reconciliación) y los comodines `results/macro_*`, `bootstrap_tft_*.json`,
`h25_sensitivity_*.csv`, `h25_bootstrap_*.json`, `reconciliation_*.csv` y
`bootstrap_reconciliation_*.json`, más los directorios `results/tuning/`,
`logs/`, `data/processed/forecasts/` (los necesita el bootstrap pareado),
`models/` (omitible con `PACK_MODELS=0`) y `mlruns/` (omitible con
`--no-mlruns`). No incluye `bootstrap_lgbm_*.json` (se generan en local con
`make bootstrap-lgbm`) ni los `*_log_excerpt.txt`. Los archivos faltantes se
omiten con advertencia.
El script imprime el `scp` exacto; desde la máquina local:

```bash
scp usuario@servidor:/ruta/absoluta/mad_disertacion/server_results_<host>_<timestamp>.tar.gz .
make import-results TARBALL=server_results_<host>_<timestamp>.tar.gz
```

`import-results` extrae el tarball, corre `python -m src.models.run_baselines
--check-only` para verificar integridad y sugiere los `git add` de los artefactos versionables
(baselines, TFT, reconciliación y H-25). Los `.ipynb`
ejecutados en el servidor se traen con `git pull` tras un push, o con `scp
usuario@servidor:~/disertacion/mad_disertacion/notebooks/<nb>.ipynb notebooks/`.

Nota para Windows: `make` puede invocar el `bash.exe` de WSL. Usar Git Bash
(el Makefile ya prefiere `C:/Program Files/Git/bin/bash.exe` mediante
`SH_BIN`) o ejecutar directamente:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate hierarchical-forecasting && bash scripts/import_results.sh <tarball>
```

`logs/` y `server_results_*.tar.gz` están en `.gitignore` y no se versionan.

## 7. Tiempos medidos

M5 completo, hardware de referencia (4 x H200, 128 GB de RAM, 16 cores).

| Etapa | Tiempo |
|---|---|
| `data` (M5 + FRED, datos ya presentes) | 16 s |
| `features` | 78 s |
| SeasonalNaive | 138,9 s (~5 s por origen) |
| LightGBM, entrenamiento por run | 98-183 s |
| `baselines` completa (incluye SHAP) | ~20 min (1.210 s) |
| Total `run_pipeline.sh all` (sin TFT) | ~22 min |
| HPO del TFT (35 trials en 4 GPU) | ~25 min |
| TFT validación (2 tandas, 3 en paralelo) | <= 3 h de pared |
| TFT test (3 tandas, 2 en paralelo) | <= 4,2 h de pared |
| `make reconcile` (val) | 2.677 s (AutoETS 1.785 s, 12.350 series x 13 orígenes; 13-94 s por modelo y estrategia) |
| `make reconcile-test` | 1.213 s (AutoETS 854 s x 5 orígenes; 5-37 s por modelo y estrategia) |
| `make tft-h25` (val) | ~150 s por modelo (13 ventanas) |
| `make tft-h25-test` | 26-33 s por modelo A, 63-71 s por modelo B |
| Notebook `05` | ~90 min en H200 |

Picos de RAM de LightGBM: A/tweedie 16,3 GB; B/tweedie 24,2 GB; C/tweedie
19,3 GB; A/regression 21,1 GB; B/regression 30,5 GB; reentrenamiento de B para
SHAP 22,6 GB.

## 8. Troubleshooting

**OOM en LightGBM (Config. B).** El pico medido es 30,5 GB. En un nodo con
menos de ~40 GB: usar un nodo con más RAM o reducir los orígenes de validación
de 13 a 4 (trimestrales) mediante `validation_windows` en `src/models/splits.py`
(divide el costo por ~3,25; el bootstrap pareado remuestrea series, no
ventanas). Esa palanca no está implementada como opción de línea de comandos.

**`nvidia-smi` no encontrado.** Normal para datos, baselines y reconciliación;
solo importa para el TFT.

**CUDA OOM con poca memoria libre aunque el run quepa en una H200.** Mirar
`nvidia-smi`: memoria ocupada sin procesos visibles indica otro
usuario/contenedor. Excluir esa GPU con `GPU_IDS` (p. ej. `GPU_IDS="0 1 3" make
tft`) y relanzar.

**`git` dentro de `tmux` falla (`ECONNREFUSED /tmp/vscode-git-*.sock` o
`Repository not found`).** El `tmux` heredó `GIT_ASKPASS` de una conexión de VS
Code ya cerrada. Usar una terminal nueva de VS Code o ejecutar:

```bash
unset GIT_ASKPASS VSCODE_GIT_ASKPASS_NODE VSCODE_GIT_ASKPASS_MAIN VSCODE_GIT_ASKPASS_EXTRA_ARGS VSCODE_GIT_IPC_HANDLE
```

**`.env` incompleto.** `setup_env.sh` avisa si faltan `FRED_API_KEY`,
`KAGGLE_USERNAME` o `KAGGLE_KEY`; copiar el `.env` real desde local.

**El servidor no tiene SLURM.** Usar `tmux` o `nohup` con `run_pipeline.sh`;
`slurm_job.sbatch` es opcional.

**El proceso se interrumpió.** Relanzar la misma etapa; los targets son
idempotentes.

**`RuntimeError: Kernel died before replying to kernel_info`.** El contenedor
trae una config de sistema de IPython heredada de una imagen de Colab
(`/etc/ipython/ipython_config.py` con `kernel_class =
'google.colab._kernel.Kernel'`); IPython la lee siempre en Linux y el kernel
muere al no encontrar `google.colab`. Arreglo sin tocar `/etc`: un lanzador que
vacía `SYSTEM_CONFIG_DIRS`, instalado en el kernelspec `python3` del entorno
(en conda, Jupyter prioriza ese kernelspec sobre el de `~/.local`):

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
real. La prueba del lanzador (`python "$KS/launch_clean.py" -f /tmp/k.json`)
queda esperando en primer plano; se sale con Ctrl-\ (Ctrl-C no funciona).
Reinstalar el entorno o `ipykernel` reescribe `kernel.json`: repetir el arreglo.

**`execvpe(/bin/bash) failed` al correr `make` en Windows.** `server-run`,
`server-pack` y los targets de TFT/reconciliación están pensados para el
servidor. En Windows `make` puede resolver el `bash.exe` de WSL
(`C:\Windows\System32\bash.exe`). Anteponer Git Bash al PATH en PowerShell
(`$env:PATH = "C:\Program Files\Git\bin;" + $env:PATH`) o pasar `SH_BIN=...`.
En local el equivalente de verificación es `make baselines-check`,
`etl-check` o `features-check`.

**Tras importar, `git status` muestra `results/` modificados solo por finales
de línea LF/CRLF.** Comprobar con `git diff --ignore-cr-at-eol --stat` y, si no
hay diferencias reales, restaurar con `git checkout -- results/`.

**Tarball truncado (`gzip: unexpected end of file`).** El Download de VS Code
puede truncar transferencias grandes. Usar `scp usuario@host:/ruta/absoluta/...
.` y comparar `sha256sum` (servidor) con `Get-FileHash -Algorithm SHA256`
(PowerShell) o `sha256sum` (Git Bash). Para confirmar que el tarball es el
reciente: `ls -lht server_results_*.tar.gz` y `tar -tzf <tarball> | grep -c
_test.parquet` debe dar 13.

**`jupyter nbconvert` en Windows falla con `ssl.SSLError: ASN1 NOT_ENOUGH_DATA`
al importar `tornado`** (almacén de certificados de Windows). No afecta al
servidor. Ejecutar con `nbclient` desde Python o abrir el notebook en VS Code.

**Notebook `06` falla con `FileNotFoundError`.** Falta ejecutar antes `04` o
`05`; el mensaje nombra el parquet y el notebook que lo produce.

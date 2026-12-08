# =============================================================================
# MAKEFILE — HIERARCHICAL DEMAND FORECASTING DISSERTATION
# Uso: make <target>
# =============================================================================

CONDA_ENV_NAME = hierarchical-forecasting
PYTHON         = python
PYTEST         = pytest
SRC_DIRS       = src tests

# Intérprete de los scripts .sh. En Windows, `bash` suele resolver al lanzador de
# WSL (sin distro instalada falla); se usa Git Bash. Sobrescribible: make SH_BIN=...
ifeq ($(OS),Windows_NT)
SH_BIN ?= C:/Program Files/Git/bin/bash.exe
else
SH_BIN ?= bash
endif

.PHONY: all setup update-env test test-cov lint format clean \
        check-env data data-m5 data-fred data-check mlflow-ui help \
        server-setup server-run server-pack import-results \
        tft-dev tft tft-serial tft-gate tft-test tft-check tft-test-check tft-tune tft-tune-summary tft-h25 tft-h25-test \
        reconcile-ets reconcile-ets-test reconcile reconcile-test reconcile-check reconcile-dev \n        figures methods-figures results-figures feature-store-dev

# ─── Ayuda ────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  HIERARCHICAL DEMAND FORECASTING — Comandos disponibles"
	@echo "  ─────────────────────────────────────────────────────────"
	@echo "  make setup          Crea el entorno conda desde environment.yml"
	@echo "  make update-env     Actualiza el entorno conda existente"
	@echo "  make test           Ejecuta tests con pytest"
	@echo "  make test-cov       Tests con reporte de cobertura HTML"
	@echo "  make lint           Ejecuta flake8 sobre src/ y tests/"
	@echo "  make format         Aplica black + isort"
	@echo "  make check-env      Verifica versiones clave del entorno"
	@echo "  make mlflow-ui      Lanza la UI de MLflow en localhost:5000"
	@echo "  make clean          Elimina archivos temporales de Python/pytest"
	@echo "  make data           Descarga M5 (~3 GB) + FRED (idempotente)"
	@echo "  make data-m5        Solo M5 — verifica o descarga"
	@echo "  make data-fred      Solo FRED — verifica o descarga"
	@echo "  make data-check     Verifica integridad sin re-descargar"
	@echo "  make etl-m5         M5 wide → long particionado en Parquet"
	@echo "  make etl-m5-dev     Igual, solo FOODS_3 (subset de desarrollo)"
	@echo "  make etl-fred-daily Alinea las 20 series FRED a frecuencia diaria"
	@echo "  make feature-store  Construye el Feature Store base (M5 + macro)"
	@echo "  make feature-store-dev Igual, solo FOODS_3 (subset de desarrollo)"
	@echo "  make quality-report Genera results/data_quality_report.html"
	@echo "  make etl-all        Pipeline ETL completo de S1 en orden"
	@echo "  make etl-check      Verifica todas las capas procesadas (S1 + S2)"
	@echo "  make macro-selection Selecciona covariables macro (MI + CCF, solo train)"
	@echo "  make macro-scaler   Ajusta el escalador z-score macro (solo train)"
	@echo "  make features       Construye la capa gold features_final (S2)"
	@echo "  make features-dev   Igual, solo FOODS_3 (subset de desarrollo)"
	@echo "  make features-check Verifica features_final (V1/V2/V3 + contrato)"
	@echo "  make feature-catalog Genera docs/feature_catalog.md desde el registro"
	@echo "  make features-all   Pipeline de feature engineering completo (S2)"
	@echo "  make wrmsse-weights Calcula escalas y pesos del WRMSSE (S3)"
	@echo "  make baselines-stats Entrena el baseline estadístico (SeasonalNaive)"
	@echo "  make baselines-lgbm Entrena el baseline LightGBM (config A, tweedie)"
	@echo "  make baselines      Orquesta la comparativa baseline completa (6 runs)"
	@echo "  make baselines-dev  Igual, en modo desarrollo (FOODS_3)"
	@echo "  make baselines-check Verifica los resultados baseline (6 runs, [GATE])"
	@echo "  make shap-analysis  Calcula la importancia SHAP del baseline LightGBM"
	@echo "  make baselines-all  Pipeline de modelos baseline completo (S3)"
	@echo "  make bootstrap-lgbm Bootstrap pareado A vs B/C (D-25; FORECASTS=data/processed/forecasts)"
	@echo "  make tft-dev        TFT A y B, semilla 1, en dev (FOODS_3; TFT_MAX_STEPS=N opcional)"
	@echo "  make tft            TFT A y B x TFT_SEEDS en paralelo (1/GPU) + ensamble + gate (servidor; N_GPUS, MAX_PARALLEL, FORCE)"
	@echo "  make tft-serial     Igual pero en serie y sin gate (local, 1 GPU)"
	@echo "  make tft-gate       [GATE CRITICO] TFT B vs TFT A en validacion (bootstrap pareado)"
	@echo "  make tft-test       TFT en test (D-21, solo tras revisar el gate) + baselines + informe"
	@echo "  make tft-check      Verifica los artefactos TFT de validacion (A y B, semillas y ensamble)"
	@echo "  make tft-test-check Verifica los artefactos TFT de test"
	@echo "  make tft-tune       HPO del TFT con Optuna (Fase 4; servidor, N_GPUS=4 workers)"
	@echo "  make tft-tune-summary Resume el estudio: JSON de mejores params, CSV y figuras"
	@echo "  make tft-h25        H-25 (sensibilidad): re-predice el TFT con input_size=168 en validacion (servidor, 1 GPU)"
	@echo "  make tft-h25-test   H-25 en TEST (D-21; exige centinela propio results/h25_sensitivity_test.csv)"
	@echo "  make reconcile-ets  Bases AutoETS de L1-L11 en validacion (S5/D-30; servidor, N_JOBS=16)"
	@echo "  make reconcile-ets-test Bases AutoETS de L1-L11 en TEST (D-21; --allow-test)"
	@echo "  make reconcile      Reconciliacion jerarquica en validacion (Base/BU/TD/TD_avg/MinT; servidor)"
	@echo "  make reconcile-test Reconciliacion en TEST 2016 (D-21/D-30; centinela results/reconciliation_test.csv)"
	@echo "  make reconcile-check Verifica los artefactos de la reconciliacion de validacion"
	@echo "  make reconcile-dev  Humo de la reconciliacion sobre FOODS_3 (local; no reportable)"
	@echo ""
	@echo "  Servidor universitario"
	@echo "  ─────────────────────────────────────────────────────────"
	@echo "  make server-setup   Prepara el entorno en el servidor (conda/GPU/.env/RAM)"
	@echo "  make server-run     Ejecuta el pipeline en el servidor (STAGE=all|data|features|baselines|tft|tft-test|check)"
	@echo "  make server-pack    Empaqueta resultados/logs/modelos del servidor en un .tar.gz"
	@echo "  make import-results Importa el .tar.gz del servidor en el repo local (TARBALL=ruta)"
	@echo ""
	@echo "  Figuras"
	@echo "  ─────────────────────────────────────────────────────────"
	@echo "  make figures         PNG fig1..fig4 del README (solo lee results/)"
	@echo "  make methods-figures PDF de Metodos del manuscrito (requiere data/processed/m5_long)"
	@echo "  make results-figures PDF de Resultados del manuscrito (solo lee results/)"
	@echo ""

# ─── Entorno ──────────────────────────────────────────────────────────────────
setup:
	conda env create -f environment.yml
	@echo ""
	@echo "  ✓ Entorno '$(CONDA_ENV_NAME)' creado."
	@echo "  → Activar con: conda activate $(CONDA_ENV_NAME)"

update-env:
	conda env update -f environment.yml --prune
	@echo "  ✓ Entorno '$(CONDA_ENV_NAME)' actualizado."

# ─── Calidad de código ────────────────────────────────────────────────────────
test:
	$(PYTEST) tests/ -v

test-cov:
	$(PYTEST) tests/ --cov=src --cov-report=html --cov-report=term-missing

lint:
	flake8 $(SRC_DIRS)

format:
	black $(SRC_DIRS)
	isort $(SRC_DIRS)

# ─── Verificación del entorno ─────────────────────────────────────────────────
check-env:
	@echo "  Verificando versiones del stack..."
	@$(PYTHON) -c "import numpy as np; print(f'  numpy:              {np.__version__}')"
	@$(PYTHON) -c "import pandas as pd; print(f'  pandas:             {pd.__version__}')"
	@$(PYTHON) -c "import torch; print(f'  torch:              {torch.__version__}')"
	@$(PYTHON) -c "import pytorch_forecasting as pf; print(f'  pytorch-forecasting:{pf.__version__}')"
	@$(PYTHON) -c "import neuralforecast; print(f'  neuralforecast:     {neuralforecast.__version__}')"
	@$(PYTHON) -c "import mlflow; print(f'  mlflow:             {mlflow.__version__}')"
	@$(PYTHON) -c "import lightgbm as lgb; print(f'  lightgbm:           {lgb.__version__}')"
	@$(PYTHON) -c "import pandera; print(f'  pandera:            {pandera.__version__}')"
	@$(PYTHON) -c "import fredapi; print(f'  fredapi:            {fredapi.__version__}')"
	@echo "  ✓ Verificación completa."

# ─── MLflow ───────────────────────────────────────────────────────────────────
mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri ./mlruns

# ─── Limpieza ─────────────────────────────────────────────────────────────────
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name "htmlcov" -delete
	find . -type f -name ".coverage" -delete
	find . -type f -name "*.log" -delete
	@echo "  ✓ Limpieza completada."

# ─── Datos ────────────────────────────────────────────────────────────────────
.PHONY: data data-m5 data-fred data-check

data: data-m5 data-fred
	@echo "  ✓ Pipeline de datos completo."

data-m5:
	@echo "  → Verificando M5 dataset..."
	@python src/data/download_m5.py || \
	  (echo "  → M5 no encontrado. Descargando (~3 GB, varios minutos)..." && \
	   python src/data/download_m5.py --force)

data-fred:
	@python -c "import pathlib; f=pathlib.Path('data/raw/fred/fred_all_series.csv'); print('  FRED ya descargado — omitiendo.' if f.exists() else '  → Descargando series FRED...')"
	@python -c "import pathlib, subprocess, sys; f=pathlib.Path('data/raw/fred/fred_all_series.csv'); sys.exit(0) if f.exists() else subprocess.run([sys.executable, '-m', 'src.data.etl_fred'], check=True)"

data-check:
	@echo "  → Verificando integridad de datos..."
	@python src/data/download_m5.py --check-only
	@python src/data/etl_fred.py --check-only

# ─── ETL (Sprint S1) ──────────────────────────────────────────────────────────
.PHONY: etl-m5 etl-m5-dev etl-fred-daily etl-all etl-check \
        feature-store feature-store-dev quality-report

etl-m5:
	@echo "  → Transformando M5 wide → long particionado..."
	@python -m src.data.etl_m5

etl-m5-dev:
	@echo "  → Construyendo subset de desarrollo (FOODS_3)..."
	@python -m src.data.etl_m5 --dev

etl-fred-daily:
	@echo "  → Alineando series FRED a frecuencia diaria (anti look-ahead)..."
	@python -m src.data.etl_fred --extended --daily

feature-store:
	@echo "  → Construyendo el Feature Store base (M5 + macro)..."
	@python -m src.data.build_feature_store

feature-store-dev:
	@echo "  → Construyendo el Feature Store de desarrollo (FOODS_3)..."
	@python -m src.data.build_feature_store --dev

quality-report:
	@echo "  → Generando el reporte de calidad de datos..."
	@python -m src.data.quality_report

etl-all: etl-m5 etl-fred-daily feature-store quality-report
	@echo "  ✓ Pipeline ETL completo (S1)."

etl-check:
	@echo "  → Verificando integridad de las capas procesadas..."
	@python -m src.data.etl_m5 --check-only
	@python -m src.data.etl_fred --check-only
	@python -m src.data.build_feature_store --check-only
	@python -m src.features.build_features --check-only
# NO se añade aquí `src.models.run_baselines --check-only`: `etl-check`
# verifica las capas de DATOS, que `make etl-all` + `make features-all`
# reconstruyen en ~40 s sobre cualquier clon del repo. Los resultados baseline
# son producto de un run de horas en otra máquina y no se commitean, así que
# encadenarlos aquí dejaría `etl-check` en rojo permanente sobre un clon
# limpio — y un check que siempre falla deja de discriminar (misma lección que
# D-08). La verificación de los baselines vive en su propio target,
# `make baselines-check`.

# ─── Feature Engineering (Sprint S2) ──────────────────────────────────────────
.PHONY: macro-selection macro-scaler features features-dev features-check \
        feature-catalog features-all

macro-selection:
	@echo "  → Seleccionando covariables macro (MI + CCF, solo train)..."
	@python -m src.features.macro_selection

macro-scaler:
	@echo "  → Ajustando el escalador z-score de covariables macro (solo train)..."
	@python -m src.features.scaling

features:
	@echo "  → Construyendo la capa gold de features derivadas (features_final)..."
	@python -m src.features.build_features

features-dev:
	@echo "  → Construyendo features_final de desarrollo (FOODS_3)..."
	@python -m src.features.build_features --dev

features-check:
	@echo "  → Verificando la integridad de features_final (V1/V2/V3)..."
	@python -m src.features.build_features --check-only

feature-catalog:
	@echo "  → Generando docs/feature_catalog.md desde el registro..."
	@python -m src.features.catalog

features-all: macro-selection macro-scaler features feature-catalog
	@echo "  ✓ Pipeline de feature engineering completo (S2)."

# ─── Modelos Baseline (Sprint S3) ──────────────────────────────────────────────
.PHONY: wrmsse-weights baselines-stats baselines-lgbm baselines baselines-dev \
        baselines-check shap-analysis baselines-all bootstrap-lgbm

FORECASTS ?= data/processed/forecasts

bootstrap-lgbm:
	@echo "  → Bootstrap pareado del WRMSSE (LightGBM A vs B/C, D-25)..."
	@python -m src.evaluation.bootstrap --forecasts-dir $(FORECASTS)

wrmsse-weights:
	@echo "  → Calculando escalas y pesos del WRMSSE (validation + test)..."
	@python -m src.evaluation.metrics

baselines-stats:
	@echo "  → Entrenando el modelo baseline estadístico (SeasonalNaive, statsforecast)..."
	@python -m src.models.baseline_stats

baselines-lgbm:
	@echo "  → Entrenando el baseline LightGBM (config A, tweedie)..."
	@python -m src.models.baseline_lgbm

baselines:
	@echo "  → Orquestando la comparativa baseline completa (6 runs, [GATE] S3)..."
	@python -m src.models.run_baselines

baselines-dev:
	@echo "  → Orquestando la comparativa baseline en modo desarrollo (FOODS_3)..."
	@python -m src.models.run_baselines --dev

baselines-check:
	@echo "  → Verificando la integridad de los resultados baseline..."
	@python -m src.models.run_baselines --check-only

# SHAP sobre la Config. B (la única con el vector macro completo): la Config. A
# no tiene covariables macro y no dice nada sobre RQ3. `--shap-only` calcula el
# SHAP sobre el booster que dejó `baselines`, sin reentrenarlo ni sobrescribir
# sus pronósticos (H-19: antes `--shap --force` reentrenaba B/tweedie y
# reemplazaba el run evaluado por otro no idéntico).
shap-analysis:
	@echo "  → Calculando la importancia SHAP del baseline LightGBM, config B (RQ3)..."
	@python -m src.models.baseline_lgbm --config B --shap-only

# `baselines` ya entrena y evalúa los 6 runs (SeasonalNaive + LightGBM); no se
# encadenan `baselines-stats`/`baselines-lgbm` para no entrenarlos dos veces.
baselines-all: wrmsse-weights baselines shap-analysis
	@echo "  ✓ Pipeline de modelos baseline completo (S3)."

# ─── S4: Temporal Fusion Transformer (Config. A vs. B) ───────────────────────
# `tft-dev` es solo para desarrollo local (FOODS_3, semilla 1). `tft` es el run
# largo (M5 completo, 3 semillas por config.) y va al servidor con GPU.
comma := ,
empty :=
space := $(empty) $(empty)
TFT_SEEDS ?= 1 2 3
TFT_SEEDS_CSV = $(subst $(space),$(comma),$(strip $(TFT_SEEDS)))
TFT_MAX_STEPS ?=
TFT_STEPS_ARG = $(if $(TFT_MAX_STEPS),--max-steps $(TFT_MAX_STEPS),)

tft-dev:
	@echo "  → TFT en modo desarrollo (FOODS_3, semilla 1, A y B)..."
	@for c in A B; do 		python -m src.models.tft --config $$c --seed 1 --dev $(TFT_STEPS_ARG) || exit 1; 	done

# Paralelismo del run final: 1 proceso por GPU y, por la RAM del contenedor
# (128 GB, ~37,5 GB por proceso), 3 procesos en val aunque haya 4 GPU y 2 en
# test (panel ~33% mayor). Vacío = el default por split de run_tft.sh.
MAX_PARALLEL ?=
# GPUs físicas a usar (p. ej. GPU_IDS="0 1 3"); vacío = 0..N-1. Excluye una GPU ocupada por
# un proceso externo (H-22).
GPU_IDS ?=

tft:
	@echo "  → TFT completo (cola paralela, N_GPUS=$(N_GPUS), MAX_PARALLEL=$(MAX_PARALLEL), semillas [$(TFT_SEEDS)])..."
	@N_GPUS=$(N_GPUS) MAX_PARALLEL=$(MAX_PARALLEL) GPU_IDS="$(GPU_IDS)" SEEDS="$(TFT_SEEDS)" "$(SH_BIN)" scripts/server/run_tft.sh val

tft-test:
	@echo "  → TFT en TEST (D-21; N_GPUS=$(N_GPUS), MAX_PARALLEL=$(MAX_PARALLEL))..."
	@N_GPUS=$(N_GPUS) MAX_PARALLEL=$(MAX_PARALLEL) GPU_IDS="$(GPU_IDS)" SEEDS="$(TFT_SEEDS)" "$(SH_BIN)" scripts/server/run_tft.sh test

tft-gate:
	@echo "  → [GATE CRITICO] TFT B vs TFT A en validación (bootstrap pareado)..."
	@python -m src.models.run_dl gate

tft-serial:
	@echo "  → TFT completo en serie: A y B x semillas [$(TFT_SEEDS)] + ensamble..."
	@for c in A B; do 		for s in $(TFT_SEEDS); do 			python -m src.models.tft --config $$c --seed $$s || exit 1; 		done; 		python -m src.models.tft --config $$c --ensemble --seeds $(TFT_SEEDS_CSV) || exit 1; 	done

tft-check:
	@echo "  → Verificando los artefactos TFT..."
	@for c in A B; do 		for s in $(TFT_SEEDS); do 			python -m src.models.tft --config $$c --seed $$s --check-only || exit 1; 		done; 		python -m src.models.tft --config $$c --ensemble --check-only || exit 1; 	done

tft-test-check:
	@echo "  → Verificando los artefactos TFT de test..."
	@for c in A B; do 		for s in $(TFT_SEEDS); do 			python -m src.models.tft --config $$c --seed $$s --split test --allow-test --check-only || exit 1; 		done; 		python -m src.models.tft --config $$c --ensemble --split test --allow-test --check-only || exit 1; 	done

# HPO con Optuna (Fase 4): FOODS_3, solo Config. A, 32 trials en 4 workers (1 por
# GPU). Requiere `make etl-m5-dev feature-store-dev features-dev`. Los ganadores
# quedan en results/tuning/tft_best_params.json y `tft`/`tft-dev` los aplican
# solos (A y B por igual).
N_GPUS ?= 4

tft-tune:
	@echo "  → HPO del TFT con Optuna ($(N_GPUS) worker(s), FOODS_3, Config. A)..."
	@N_GPUS=$(N_GPUS) "$(SH_BIN)" scripts/server/tune_tft.sh

# H-25: analisis de sensibilidad (no sustituye a los pronosticos oficiales); 6 predicciones por split.
tft-h25:
	@echo "  → H-25: re-prediccion del TFT con input_size=168 (val)..."
	@GPU_IDS="$(GPU_IDS)" "$(SH_BIN)" scripts/server/run_h25.sh val

tft-h25-test:
	@echo "  → H-25 en TEST (D-21; --allow-test)..."
	@GPU_IDS="$(GPU_IDS)" "$(SH_BIN)" scripts/server/run_h25.sh test

tft-tune-summary:
	@echo "  → Resumiendo el estudio de Optuna del TFT..."
	@python -m src.models.tune_tft --summarize

# ─── Servidor universitario ───────────────────────────────────────────────────
# Ver docs/SERVER.md para la guía completa.
.PHONY: server-setup server-run server-pack import-results

STAGE   ?= all
TARBALL ?=

server-setup:
	@echo "  → Preparando el entorno en el servidor universitario..."
	@"$(SH_BIN)" scripts/server/setup_env.sh

server-run:
	@echo "  → Ejecutando el pipeline en el servidor (STAGE=$(STAGE))..."
	@"$(SH_BIN)" scripts/server/run_pipeline.sh $(STAGE)

server-pack:
	@echo "  → Empaquetando resultados del servidor..."
	@"$(SH_BIN)" scripts/server/pack_results.sh

import-results:
ifeq ($(TARBALL),)
	@echo "  ✗ Falta TARBALL=ruta/al/server_results_*.tar.gz"
	@exit 1
endif
	@echo "  → Importando resultados desde $(TARBALL)..."
	@"$(SH_BIN)" scripts/import_results.sh $(TARBALL)

# ─── Reconciliación jerárquica (S5, D-30) ────────────────────────────────────
# Cómputo pesado (AutoETS en 12.350 series x 18 orígenes, MinT sobre 42.840
# nodos): solo en el servidor. En local, `reconcile-dev` es un humo sobre FOODS_3.
N_JOBS ?= 16

reconcile-ets:
	@echo "  → Bases AutoETS de L1-L11 en validación (N_JOBS=$(N_JOBS))..."
	@N_JOBS=$(N_JOBS) "$(SH_BIN)" scripts/server/run_reconcile.sh val ets

reconcile-ets-test:
	@echo "  → Bases AutoETS de L1-L11 en TEST (D-21; --allow-test; N_JOBS=$(N_JOBS))..."
	@N_JOBS=$(N_JOBS) "$(SH_BIN)" scripts/server/run_reconcile.sh test ets

reconcile:
	@echo "  → Reconciliación jerárquica en validación (bases ETS + 4 modelos x 6 estrategias)..."
	@N_JOBS=$(N_JOBS) "$(SH_BIN)" scripts/server/run_reconcile.sh val

reconcile-test:
	@echo "  → Reconciliación jerárquica en TEST (D-21/D-30; centinela results/reconciliation_test.csv)..."
	@N_JOBS=$(N_JOBS) "$(SH_BIN)" scripts/server/run_reconcile.sh test

reconcile-check:
	@echo "  → Verificando los artefactos de la reconciliación (validación)..."
	@python -m src.reconciliation.hierarchical_reconciliation --split val --check-only

reconcile-dev:
	@echo "  → Humo de la reconciliación en dev (FOODS_3, 2 ventanas; no reportable)..."
	@python -m src.reconciliation.base_ets --split val --dev --max-origins 2 --n-jobs 1 --force
	@python -m src.reconciliation.hierarchical_reconciliation --split val --dev --max-windows 2 --force

# ─── Figuras ──────────────────────────────────────────────────────────────────
# Cada script escribe siempre a figures/. Los 6 PDF del manuscrito están versionados.
figures:
	@echo "  → Generando figures/fig1..fig4 (PNG del README, desde results/)..."
	@$(PYTHON) scripts/make_figures.py

# Requiere data/processed/m5_long (make etl-m5) y results/macro_shift_ranges.csv.
methods-figures:
	@echo "  → Generando los PDF de Métodos del manuscrito (requiere data/processed/m5_long)..."
	@$(PYTHON) scripts/make_methods_figures.py

# Solo lee results/ (sin datos crudos ni GPU).
results-figures:
	@echo "  → Generando los PDF de Resultados del manuscrito (solo lee results/)..."
	@$(PYTHON) scripts/make_results_figures.py

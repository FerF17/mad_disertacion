# =============================================================================
# MAKEFILE — HIERARCHICAL DEMAND FORECASTING DISSERTATION
# Uso: make <target>
# =============================================================================

CONDA_ENV_NAME = hierarchical-forecasting
PYTHON         = python
PYTEST         = pytest
SRC_DIRS       = src tests

.PHONY: all setup update-env install-hooks test test-cov lint format clean \
        check-env data data-m5 data-fred data-check mlflow-ui help

# ─── Ayuda ────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  HIERARCHICAL DEMAND FORECASTING — Comandos disponibles"
	@echo "  ─────────────────────────────────────────────────────────"
	@echo "  make setup          Crea el entorno conda desde environment.yml"
	@echo "  make update-env     Actualiza el entorno conda existente"
	@echo "  make install-hooks  Instala pre-commit hooks + genera .secrets.baseline"
	@echo "  make test           Ejecuta tests con pytest"
	@echo "  make test-cov       Tests con reporte de cobertura HTML"
	@echo "  make lint           Ejecuta todos los pre-commit hooks"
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
	@echo "  make etl-census     Ingesta del US Census Bureau (MARTS)"
	@echo "  make feature-store  Construye el Feature Store base (M5 + macro)"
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
	@echo "  make baselines-stats Entrena los 7 modelos baseline estadísticos"
	@echo "  make baselines-lgbm Entrena el baseline LightGBM (config A, tweedie)"
	@echo "  make baselines      Orquesta la comparativa baseline completa (12 runs)"
	@echo "  make baselines-dev  Igual, en modo desarrollo (FOODS_3)"
	@echo "  make baselines-check Verifica los resultados baseline (12 runs, [GATE])"
	@echo "  make shap-analysis  Calcula la importancia SHAP del baseline LightGBM"
	@echo "  make baselines-all  Pipeline de modelos baseline completo (S3)"
	@echo ""

# ─── Entorno ──────────────────────────────────────────────────────────────────
setup:
	conda env create -f environment.yml
	@echo ""
	@echo "  ✓ Entorno '$(CONDA_ENV_NAME)' creado."
	@echo "  → Activar con: conda activate $(CONDA_ENV_NAME)"
	@echo "  → Luego ejecutar: make install-hooks"

update-env:
	conda env update -f environment.yml --prune
	@echo "  ✓ Entorno '$(CONDA_ENV_NAME)' actualizado."

install-hooks:
	@echo "  → Generando .secrets.baseline..."
	detect-secrets scan \
	    --exclude-files '.*\.env\.example' \
	    --exclude-files '.*setup\.md' \
	    > .secrets.baseline
	pre-commit install
	pre-commit install --hook-type commit-msg
	@echo "  ✓ Pre-commit hooks instalados."
	@echo "  ✓ .secrets.baseline generado."

# ─── Calidad de código ────────────────────────────────────────────────────────
test:
	$(PYTEST) tests/ -v

test-cov:
	$(PYTEST) tests/ --cov=src --cov-report=html --cov-report=term-missing

lint:
	pre-commit run --all-files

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
	@$(PYTHON) -c "import fastapi; print(f'  fastapi:            {fastapi.__version__}')"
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
.PHONY: etl-m5 etl-m5-dev etl-fred-daily etl-census etl-all etl-check \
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

etl-census:
	@echo "  → Ingesta del US Census Bureau (MARTS)..."
	@python -m src.data.etl_census

feature-store:
	@echo "  → Construyendo el Feature Store base (M5 + macro)..."
	@python -m src.data.build_feature_store

feature-store-dev:
	@echo "  → Construyendo el Feature Store de desarrollo (FOODS_3)..."
	@python -m src.data.build_feature_store --dev

quality-report:
	@echo "  → Generando el reporte de calidad de datos..."
	@python -m src.data.quality_report

etl-all: etl-m5 etl-fred-daily etl-census feature-store quality-report
	@echo "  ✓ Pipeline ETL completo (S1)."

etl-check:
	@echo "  → Verificando integridad de las capas procesadas..."
	@python -m src.data.etl_m5 --check-only
	@python -m src.data.etl_fred --check-only
	@python -m src.data.etl_census --check-only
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
        baselines-check shap-analysis baselines-all

wrmsse-weights:
	@echo "  → Calculando escalas y pesos del WRMSSE (validation + test)..."
	@python -m src.evaluation.metrics

baselines-stats:
	@echo "  → Entrenando los modelos baseline estadísticos (statsforecast)..."
	@python -m src.models.baseline_stats

baselines-lgbm:
	@echo "  → Entrenando el baseline LightGBM (config A, tweedie)..."
	@python -m src.models.baseline_lgbm

baselines:
	@echo "  → Orquestando la comparativa baseline completa (12 runs, [GATE] S3)..."
	@python -m src.models.run_baselines

baselines-dev:
	@echo "  → Orquestando la comparativa baseline en modo desarrollo (FOODS_3)..."
	@python -m src.models.run_baselines --dev

baselines-check:
	@echo "  → Verificando la integridad de los resultados baseline..."
	@python -m src.models.run_baselines --check-only

shap-analysis:
	@echo "  → Calculando la importancia SHAP del baseline LightGBM (RQ3)..."
	@python -m src.models.baseline_lgbm --shap

baselines-all: wrmsse-weights baselines-stats baselines-lgbm baselines shap-analysis
	@echo "  ✓ Pipeline de modelos baseline completo (S3)."

"""
Configuración centralizada del proyecto.

Este módulo carga las variables de entorno desde el archivo .env ubicado
en la raíz del proyecto y expone constantes tipadas para uso en todo el
codebase. Es el único punto de entrada para configuración — ningún otro
módulo debe leer variables de entorno directamente.

Uso:
    from src.config import FRED_API_KEY, M5_FORECAST_HORIZON, RANDOM_SEED
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ─── Carga de variables de entorno ────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# ─── Paths del proyecto ───────────────────────────────────────────────────────
PROJECT_ROOT: Path = _PROJECT_ROOT
DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(_PROJECT_ROOT / "data")))
RAW_DATA_DIR: Path = Path(os.getenv("RAW_DATA_DIR", str(DATA_DIR / "raw")))
PROCESSED_DATA_DIR: Path = Path(
    os.getenv("PROCESSED_DATA_DIR", str(DATA_DIR / "processed"))
)
EXTERNAL_DATA_DIR: Path = Path(
    os.getenv("EXTERNAL_DATA_DIR", str(DATA_DIR / "external"))
)
MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", str(_PROJECT_ROOT / "models")))
RESULTS_DIR: Path = Path(os.getenv("RESULTS_DIR", str(_PROJECT_ROOT / "results")))
FIGURES_DIR: Path = Path(os.getenv("FIGURES_DIR", str(_PROJECT_ROOT / "figures")))

# ─── Paths canónicos por fuente (capa raw / bronze) ──────────────────────────
# Todo módulo debe derivar sus rutas de aquí.
RAW_M5_DIR: Path = RAW_DATA_DIR / "m5"
RAW_FRED_DIR: Path = RAW_DATA_DIR / "fred"

# ─── Paths de la capa processed (silver) — Sprint S1 ─────────────────────────
# m5_long/       : ventas en formato long, particionado year=YYYY/store_id=XX
# fred_daily     : series FRED alineadas a frecuencia diaria (lag 1 mes)
# feature_store/ : join de las dos fuentes — insumo de Sprint S2
M5_LONG_DIR: Path = PROCESSED_DATA_DIR / "m5_long"
M5_LONG_DEV_DIR: Path = PROCESSED_DATA_DIR / "m5_long_dev"
FRED_DAILY_PATH: Path = PROCESSED_DATA_DIR / "fred_daily.parquet"
FEATURE_STORE_DIR: Path = PROCESSED_DATA_DIR / "feature_store"
FEATURE_STORE_DEV_DIR: Path = PROCESSED_DATA_DIR / "feature_store_dev"
DATA_QUALITY_REPORT_PATH: Path = RESULTS_DIR / "data_quality_report.html"

# Claves de particionado del Parquet. year permite leer solo el rango temporal
# de cada split; store_id permite el subsetting por tienda de la contingencia R06.
PARQUET_PARTITION_KEYS: tuple[str, ...] = ("year", "store_id")

# ─── Credenciales de API ──────────────────────────────────────────────────────
FRED_API_KEY: str | None = os.getenv("FRED_API_KEY")
KAGGLE_USERNAME: str | None = os.getenv("KAGGLE_USERNAME")
KAGGLE_KEY: str | None = os.getenv("KAGGLE_KEY")

# ─── Reproducibilidad ────────────────────────────────────────────────────────
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))

# ─── MLflow ───────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
MLFLOW_EXPERIMENT_NAME: str = os.getenv(
    "MLFLOW_EXPERIMENT_NAME", "hierarchical-demand-forecasting"
)

# ─── Splits temporales del M5 (fijos — no modificar) ─────────────────────────
# Fuente: M5 Competition official specification
M5_TRAIN_END: str = "2014-12-31"  # Fin del conjunto de entrenamiento
M5_VAL_START: str = "2015-01-01"  # Inicio del conjunto de validación (solo HPO)
M5_VAL_END: str = "2015-12-31"  # Fin de validación
M5_TEST_START: str = (
    "2016-01-01"  # Inicio del test set — NO TOCAR hasta evaluación final
)
M5_TEST_END: str = "2016-06-19"  # Fin del test set
M5_FORECAST_HORIZON: int = 28  # h = 28 días (especificación oficial M5)
M5_N_HIERARCHICAL_LEVELS: int = 12  # niveles de la jerarquía M5

# ─── Cobertura real de los datos M5 descargados ──────────────────────────────
# IMPORTANTE (hallazgo S1): calendar.csv cubre 1.969 días (hasta 2016-06-19),
# pero sales_train_evaluation.csv solo contiene d_1 … d_1941 (hasta 2016-05-22).
# Los últimos 28 días (d_1942 … d_1969) son el conjunto de evaluación oculto de
# la competición y NO están en los archivos públicos de Kaggle. Por tanto el
# test set efectivo termina en M5_SALES_END, no en M5_TEST_END.
# Ver la sección "Cobertura efectiva del test" más abajo para la justificación.
M5_DAY_ONE: str = "2011-01-29"  # d_1
M5_SALES_END: str = "2016-05-22"  # d_1941 — último día con ventas observadas
M5_SALES_LAST_D: int = 1941  # índice del último día disponible
M5_CALENDAR_END: str = "2016-06-19"  # d_1969 — fin de calendar.csv
M5_N_SERIES: int = 30_490  # series al nivel hoja (tienda × ítem)
M5_STATES: tuple[str, ...] = ("CA", "TX", "WI")
M5_CATEGORIES: tuple[str, ...] = ("HOBBIES", "HOUSEHOLD", "FOODS")

# ─── Subset de desarrollo (contingencia R06) ─────────────────────────────────
# El ETL puede emitir un subset reducido para iterar en CPU local durante
# S2–S4 sin recorrer las 30.490 series. FOODS_3 es el departamento más grande
# y el de mayor peso en el WRMSSE, por lo que es representativo del problema.
DEV_SUBSET_DEPT: str = "FOODS_3"

# ─── Alineación temporal de series macro (anti look-ahead bias, R07) ─────────
# El valor del mes t se publica con rezago y solo puede usarse a partir del
# mes t + FRED_ALIGN_LAG_MONTHS. Ver src/data/etl_fred.py::align_to_daily.
FRED_ALIGN_LAG_MONTHS: int = 1
FRED_COLUMN_PREFIX: str = "fred_"  # prefijo de las columnas macro en el store

# ─── Indicadores FRED core (Tabla 2 del plan de disertación) ─────────────────
# Frecuencia: mensual. Alineación a diaria via forward-fill con lag de 1 mes
# para evitar look-ahead bias (información del mes t asignada desde t+1).
FRED_CORE_INDICATORS: dict[str, str] = {
    "PCE": "Personal Consumption Expenditures",
    "CPIAUCSL": "Consumer Price Index (All Urban Consumers)",
    "UNRATE": "Civilian Unemployment Rate",
    "UMCSENT": "University of Michigan Consumer Sentiment",
    "CSUSHPISA": "S&P/Case-Shiller U.S. National Home Price Index",
    "TOTALSL": "Total Consumer Credit Outstanding",
    "RSXFS": "Retail Sales (excl. Motor Vehicles)",
    "INDPRO": "Industrial Production Index",
}

# Indicadores extendidos para la config. B (tratamiento completo)
# Basados en FRED-MD (McCracken & Ng, 2020) — se completan en Sprint S1
FRED_EXTENDED_INDICATORS: dict[str, str] = {
    **FRED_CORE_INDICATORS,
    "DSPIC96": "Real Disposable Personal Income",
    "HOUST": "Housing Starts: Total",
    "M2SL": "M2 Money Stock",
    "T10Y2Y": "10-Year minus 2-Year Treasury Spread (yield curve)",
    "VIXCLS": "CBOE Volatility Index (VIX)",
    "DCOILWTICO": "Crude Oil Prices (WTI)",
    "USEPUINDXD": "US Economic Policy Uncertainty Index",
    "JTSJOL": "Job Openings: Total Nonfarm",
    "ISRATIO": "Total Business: Inventories to Sales Ratio",
    "RETAILIMSA": "Retailers Inventories",
    "PPIFIS": "Producer Price Index by Commodity: Final Demand",
    "DTWEXBGS": "Nominal Broad U.S. Dollar Index",
}

# ─── Feature Store final y selección macro — Sprint S2 ───────────────────────
# `FEATURES_FINAL_DIR` sustituye al `features_final.parquet` del plan maestro.
# Un solo Parquet con 59,2 M filas × ~123 columnas (tras sumar lags, rolling y
# dummies de calendario a las 39 de S1) pesaría ~2,5 GB y forzaría a
# materializarlo entero en RAM tanto para escribirlo como para leerlo. Se
# mantiene en su lugar el particionado `year=YYYY/store_id=XX/` ya usado por
# `feature_store/` en S1: permite escribir y leer por partición y escala al
# resto del dataset sin cambiar de estrategia de I/O.
FEATURES_FINAL_DIR: Path = PROCESSED_DATA_DIR / "features_final"
FEATURES_FINAL_DEV_DIR: Path = PROCESSED_DATA_DIR / "features_final_dev"
MACRO_SCALER_PATH: Path = RESULTS_DIR / "macro_scaler.json"
MACRO_SELECTION_PATH: Path = RESULTS_DIR / "macro_feature_selection.json"
MACRO_SELECTION_MATRIX_PATH: Path = RESULTS_DIR / "macro_selection_matrix.csv"
FEATURE_CATALOG_PATH: Path = PROJECT_ROOT / "docs" / "feature_catalog.md"

# Claves que identifican una serie individual (tienda × ítem). Todo lag y
# rolling de `src/features/temporal.py` se calcula `.over(SERIES_KEYS)`: es
# la garantía de que ninguna feature de una serie se contamina con datos de
# la serie contigua en el orden de filas.
SERIES_KEYS: tuple[str, ...] = ("item_id", "store_id")

FEATURE_LAGS: tuple[int, ...] = (1, 7, 14, 28, 365)
FEATURE_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28)
FEATURE_ROLLING_STATS: tuple[str, ...] = ("mean", "std", "q25", "q75")

# Un pronóstico DIRECTO a horizonte h emitido en el origen T solo puede
# depender, en el paso j-ésimo (j = 1..h), de observaciones hasta T: la
# observación y(T+j-1) todavía no existe cuando el modelo produce esa
# predicción. Por eso el catálogo de features de sales mantiene DOS familias
# de estadísticos rolling con distinto offset: "H1" (offset=1, válida solo
# para un modelo autoregresivo de un paso o para el propio día del feature
# store) y "H28" (offset=FEATURE_HORIZON_SAFE_OFFSET, la única utilizable por
# un modelo directo a h=28 en cualquiera de sus 28 pasos). Ver
# `src/features/temporal.py::FeatureSpec.min_available_lag`.
FEATURE_HORIZON_SAFE_OFFSET: int = M5_FORECAST_HORIZON  # 28

# `lag_365` deja nulos los primeros 365 días de cada serie (365 / 1941 ≈
# 25,5% del train). El artefacto CONSERVA esos nulos —no se imputan ni se
# recortan filas— pero todos los modelos de la comparativa entrenan a partir
# de `MODEL_TRAIN_START` (= M5_DAY_ONE + FEATURE_WARMUP_DAYS), con la MISMA
# ventana de entrenamiento. La alternativa —dejar que cada modelo use todas
# las filas que tolera (LightGBM soporta nulos, el TFT no)— confundiría el
# efecto del modelo con el efecto del tamaño del training set en la tabla
# comparativa del Cap. 4, que es exactamente lo que esta constante evita.
FEATURE_WARMUP_DAYS: int = max(FEATURE_LAGS)  # 365
MODEL_TRAIN_START: str = "2012-01-29"  # d_366 = M5_DAY_ONE + FEATURE_WARMUP_DAYS

MACRO_TOP_K: int = 10  # Config. C del §4.4 del plan maestro (tratamiento macro)
MACRO_MI_N_NEIGHBORS: int = 3  # k del estimador KSG de mutual_info_regression

# El n efectivo de la selección de covariables macro es ~47 meses (2012-01 →
# 2015-12 tras aplicar FEATURE_WARMUP_DAYS): las series macro son mensuales y
# nacionales, no observaciones a nivel serie×día, así que no escalan con las
# 59,2 M filas del feature store. Con un n tan bajo el estimador de
# información mutua tiene varianza alta y el ranking de variables es
# inestable frente al remuestreo. La selección se estabiliza por frecuencia
# de aparición en un moving block bootstrap: los bloques preservan la
# dependencia serial de la serie macro, algo que un bootstrap i.i.d. sobre
# observaciones mensuales violaría (dos meses consecutivos no son
# intercambiables).
MACRO_CCF_MAX_LAG: int = 12
MACRO_SELECTION_BOOTSTRAP: int = 200
MACRO_SELECTION_BLOCK_MONTHS: int = 12

# polars calcula desviaciones estándar y varianzas con ddof=1 por defecto;
# scikit-learn (usado en la selección y el escalado macro de S2) usa ddof=0.
# Se deja explícito aquí, en vez de confiar en el default de cada librería, y
# se graba en `MACRO_SCALER_PATH` para que S3/S4 puedan reproducir el
# escalado exacto sin tener que inspeccionar el código que lo generó.
MACRO_ZSCORE_DDOF: int = 0

# Corrección del defecto metodológico detectado tras la primera ejecución de
# la selección de Config. C: el bootstrap por frecuencia (arriba) no
# distingue una MI genuina de un empate en cero (`mutual_info_regression`
# recorta a 0 los KSG negativos) ni fija un umbral de significancia frente
# al ruido del estimador con n ~ 47. Se añade un test de permutación por
# bloques que preserva la dependencia serial (ver
# `permutation_null_mi` en `src/features/macro_selection.py`). 400
# repeticiones dan un error estándar del p-valor estimado de
# sqrt(0,05·0,95/400) ≈ 0,011 en la frontera alpha=0,05 — suficiente para no
# confundir un indicador "justo significativo" con uno que no lo es, sin
# encarecer `--force` (400 × 20 indicadores es del mismo orden que las 200
# réplicas del bootstrap ya existente).
MACRO_PERMUTATION_REPS: int = 400
# Umbral convencional (Fisher, 1925). No se ajusta por comparaciones
# múltiples (20 indicadores candidatos): la Config. C es un ejercicio
# exploratorio para la RQ3 ("qué indicadores exhiben señal"), no una prueba
# confirmatoria de una hipótesis única — un Bonferroni aquí dejaría la
# Config. C vacía y ocultaría la pregunta de investigación en vez de
# responderla. Se documenta la falta de corrección como limitación en el
# Cap. 4, no se disimula subiendo el umbral.
MACRO_SIGNIFICANCE_ALPHA: float = 0.05

# ─── Constantes de modelado — Sprint S3 ──────────────────────────────────────

# ─── Cobertura efectiva del test (H-01, resuelto en S3) ──────────────────────
# Los archivos públicos de Kaggle terminan en d_1941 (2016-05-22); los 28 días
# finales (d_1942–d_1969) son el conjunto de evaluación oculto de la
# competencia (ver H-01 en el registro de diseño (tag git `design-log`)). Decisión tomada en S3: el test
# set se declara como 2016-01-01 → 2016-05-22 = 143 días = 5 ventanas
# completas de h=28, en vez de esperar a recuperar el ground truth oficial.
# M5_TEST_END NO se modifica: es la especificación oficial del M5 y hay tests
# que la fijan (TestM5Constants.test_temporal_split_order).
M5_TEST_END_EFFECTIVE: str = M5_SALES_END  # "2016-05-22"
# M5_TEST_START .. M5_TEST_END_EFFECTIVE, ambos extremos inclusive.
M5_TEST_N_DAYS: int = 143

# ─── Disponibilidad macro a horizonte de pronóstico (H-09) ───────────────────
# FRED_ALIGN_LAG_MONTHS = 1 garantiza que el dato de la fecha t provenga de
# mes(t) − 1, lo cual es CAUSAL respecto de t (ver D-02 / D-12). Pero en un
# pronóstico DIRECTO a horizonte 28 eso no basta: desde un origen T, los días
# del horizonte que caen en mes(T) + 1 reciben macro de mes(T), que aún no se
# ha publicado en T. Ejemplo verificado sobre el artefacto: date=2015-02-12 →
# macro_source_month=2015-01-01, pero desde el origen T=2015-01-15 el dato de
# enero-2015 solo se publica el 2015-02-01 — en T todavía no existe. Con un
# rezago efectivo de 2 meses para modelado, mes(t) − 2 ≤ mes(T) − 1 para todo
# t ≤ T + 28, que es la garantía que se necesita. Es la misma distinción que
# D-12 hace entre causalidad (propiedad de la tabla) y disponibilidad a
# horizonte (propiedad del esquema de pronóstico), aplicada a la capa macro.
# NO requiere reconstruir features_final/: FRED_ALIGN_LAG_MONTHS sigue en 1 y
# el artefacto de S2 no se toca. El rezago adicional se aplica al ensamblar el
# dataset de modelado (src/models/dataset.py, Fase 2), donde se conoce el
# origen T de cada ventana de pronóstico.
MACRO_MODEL_LAG_MONTHS: int = 2

# `MODEL_TRAIN_START` (D-14, arriba) se fijó mirando SOLO el warm-up de
# `sales_lag_365`: d_366 = M5_DAY_ONE + FEATURE_WARMUP_DAYS. Con
# `MACRO_MODEL_LAG_MONTHS = 2` (H-09, justo arriba) aparece un SEGUNDO
# warm-up, independiente del de `sales`: el frame macro mensual arranca en
# 2010-12 (primer `macro_source_month` del artefacto), la covariable `_yoy`
# necesita 12 meses de historia para su primer valor no nulo (2011-12,
# verificado sobre `features_final` real), y con el rezago de modelado de 2
# meses la primera fecha de calendario que puede servir ese dato es
# 2012-02-01 (`mes(2012-02) − 2 = 2011-12`, exactamente el primer mes
# disponible). Descubierto al ensamblar por primera vez el dataset de
# modelado de la Config. B/C (`src/models/dataset.py::load_modeling_frame`):
# con `MODEL_TRAIN_START` a secas, los 3 primeros días de la ventana
# (2012-01-29 a 2012-01-31) piden el mes 2011-11, un mes antes del primero
# disponible, y quedan con `_yoy` nulo.
#
# `MODEL_TRAIN_START_EFFECTIVE` es el MÁXIMO de ambos warm-ups (el de
# `sales_lag_365` y el de la macro `_yoy` bajo H-09) y es el origen real de
# entrenamiento de TODOS los modelos de la comparativa — se aplica por igual
# a las configs A, B y C, aunque A no use ninguna covariable macro:
# `MODEL_TRAIN_START` existe (D-14) precisamente para que las tres
# configuraciones compartan una única ventana de entrenamiento y la tabla
# comparativa del Cap. 4 no confunda el efecto del modelo con el efecto del
# tamaño del training set; dejar que A arrancara 3 días antes que B/C
# rompería exactamente esa comparabilidad por un margen que no vale la pena.
#
# Arreglarlo de raíz (re-descargar el catálogo FRED desde 2009-12 en
# vez de 2010-12, para que `_yoy` tenga historia suficiente ya en 2011-11) se
# descartó: cambiaría `n_valid`/`n_months` en `src/features/macro_selection.py`
# y podría alterar `config_c_columns`, invalidando `results/
# macro_feature_selection.json` (commiteado, Sprint S2) a cambio de evitar la
# pérdida de solo 3 días de entrenamiento (~0,28% del train, ver
# `tests/test_dataset.py::test_all_configurations_share_the_same_training_window`).
MODEL_TRAIN_START_EFFECTIVE: str = "2012-02-01"

# ─── Protocolo de backtesting ────────────────────────────────────────────────
MODEL_SEASONAL_PERIOD: int = 7  # estacionalidad semanal de las ventas diarias del M5
BACKTEST_N_ORIGINS_VAL: int = 13  # 365 // 28 — orígenes de validación en 2015
# 143 // 28 — orígenes de test en la ventana efectiva de H-01 (M5_TEST_N_DAYS).
BACKTEST_N_ORIGINS_TEST: int = 5
BOOTSTRAP_B: int = 1_000  # réplicas del bootstrap para el [GATE] de S3
BOOTSTRAP_ALPHA: float = 0.05  # nivel de significancia del intervalo (95%)

# ─── LightGBM: hiperparámetros fijos, idénticos en las configs A/B/C ─────────
# Fijos e IDÉNTICOS entre las configuraciones A/B/C: el único factor que debe
# variar entre brazos es el conjunto de features (§1.2 y §5.2 del plan
# maestro — "manteniendo constante la arquitectura base"). Tunearlos por
# configuración introduciría el presupuesto de HPO como un segundo factor y
# debilitaría la interpretación causal del [GATE] de S3. Optuna queda para
# S4, como prevé el plan.
# Ventas SKU-día: conteos dispersos con muchos ceros — tweedie es el objetivo
# principal de las tres configuraciones.
LGBM_OBJECTIVE_PRIMARY: str = "tweedie"
# Cercano a Poisson (1.0); valor estándar para demanda intermitente tipo M5.
LGBM_TWEEDIE_VARIANCE_POWER: float = 1.1
# L2 — chequeo de robustez frente al objetivo tweedie, mismos hiperparámetros.
LGBM_OBJECTIVE_ROBUSTNESS: str = "regression"

# La máquina de desarrollo tiene 16 cores físicos. Se fija explícito en vez de
# -1 (todos los cores disponibles de LightGBM) para que el valor quede
# registrado en MLflow y el entrenamiento sea reproducible en otra máquina
# con un conteo de cores distinto.
N_JOBS: int = 16

# objective NO vive en LGBM_PARAMS: se inyecta aparte para poder entrenar
# tweedie y L2 con exactamente los mismos hiperparámetros restantes.
LGBM_PARAMS: dict = {
    # Conservador; se compensa con LGBM_NUM_BOOST_ROUND + early stopping.
    "learning_rate": 0.05,
    # 2**8 - 1; interacciones entre ~130 features sin sobreajustar.
    "num_leaves": 255,
    # Regulariza contra el ruido de la demanda intermitente a nivel SKU-día.
    "min_data_in_leaf": 200,
    # Submuestreo de columnas por árbol — regularización + velocidad.
    "feature_fraction": 0.8,
    # Submuestreo de filas por iteración — regularización + velocidad.
    "bagging_fraction": 0.8,
    "bagging_freq": 1,  # bagging_fraction solo actúa si bagging_freq > 0
    "lambda_l2": 0.1,  # regularización L2 leve sobre los pesos de las hojas
    # Default de LightGBM; resolución suficiente para lags y rolling continuos.
    "max_bin": 255,
    "verbosity": -1,  # silencia el log (el [GATE] se audita vía MLflow)
    "seed": RANDOM_SEED,  # reproducibilidad del bagging/feature_fraction
    "num_threads": N_JOBS,  # ver rationale de N_JOBS más arriba
    # H-19: sin estas dos, LightGBM multihilo no reproduce el mismo modelo
    # entre ejecuciones con la misma semilla (medido: 0,664427 vs. 0,665709
    # en B/tweedie). `deterministic` exige fijar el modo de construcción del
    # histograma; `force_row_wise` es el recomendado con muchas filas.
    "deterministic": True,
    "force_row_wise": True,
}
# Cota superior de árboles; el early stopping decide el número real usado.
LGBM_NUM_BOOST_ROUND: int = 2_000
# ~5% de LGBM_NUM_BOOST_ROUND; evita parar en un mínimo local ruidoso.
LGBM_EARLY_STOPPING_ROUNDS: int = 100

# ─── Artefactos de S3 ────────────────────────────────────────────────────────
MLFLOW_EXPERIMENT_BASELINE: str = "baseline_comparison"
FORECASTS_DIR: Path = PROCESSED_DATA_DIR / "forecasts"
WRMSSE_WEIGHTS_PATH: Path = RESULTS_DIR / "wrmsse_weights.parquet"
BASELINE_RESULTS_PATH: Path = RESULTS_DIR / "baseline_results.csv"
BASELINE_METRICS_PATH: Path = RESULTS_DIR / "baseline_metrics.json"
SHAP_BASELINE_PATH: Path = RESULTS_DIR / "shap_baseline_lgbm.csv"

# ─── Artefactos y constantes de S4 (TFT, Config. A vs. B) ────────────────────
# Experimento de MLflow del plan maestro para los modelos de deep learning,
# separado de `MLFLOW_EXPERIMENT_BASELINE` para que S3 y S4 no se mezclen.
MLFLOW_EXPERIMENT_DL: str = "dl_main_experiment"

# Holdout de early stopping del TFT: los últimos 56 días del train
# (nov-dic 2014), es decir 2 horizontes de 28 días. Es el mínimo que acepta
# `NeuralForecast.fit` (`val_size >= h`) con margen para más de una ventana de
# validación, y queda DENTRO de train (<= `M5_TRAIN_END`): resuelve H-15,
# porque el early stopping ya no mira las 13 ventanas de 2015 sobre las que
# luego se reporta el WRMSSE.
TFT_VAL_SIZE: int = 56
# Semillas por configuración (D-26): el pronóstico principal de cada config. es
# la media de las 3 semillas, que reduce la varianza de semilla (H-19).
TFT_SEEDS: tuple[int, ...] = (1, 2, 3)

# Hiperparámetros del TFT, FIJOS e idénticos en A y B (D-19/D-26): el único
# factor que puede variar entre brazos son las covariables futuras. Optuna los
# sustituirá en la Fase 4 (tuneando solo la Config. A y congelándolos para B).
# La pérdida NO vive aquí: se instancia en `src/models/tft.py` (MSE, porque el
# WRMSSE es un error cuadrático y MAE predice la mediana, ~0 en series
# intermitentes).
TFT_PARAMS: dict = {
    # 4 horizontes (4 x 28) de historia cruda de `y`: cubre 16 semanas, es
    # decir la estacionalidad semanal y el ciclo mensual sin inflar la memoria.
    "input_size": 112,
    # Compromiso capacidad/coste con 30.490 series; el LSTM/atención crecen de
    # forma cuadrática con este valor.
    "hidden_size": 64,
    "n_head": 4,  # default de neuralforecast; divide a hidden_size
    "dropout": 0.1,  # regularización del GRN/LSTM frente al ruido SKU-día
    "attn_dropout": 0.0,  # default; la atención ya es de baja dimensión
    "learning_rate": 1e-3,  # default de Adam para TFT, estable con scaler robust
    # Cota superior de pasos; el early stopping decide el número real usado.
    "max_steps": 3_000,
    "batch_size": 32,  # series por batch
    "windows_batch_size": 1_024,  # ventanas muestreadas por paso
    # Solo INFERENCIA (validación/predict): no cambian el modelo ajustado ni el
    # val_loss (media ponderada por nº de ventanas). Los defaults de
    # neuralforecast (32 series / 1.024 ventanas) subutilizan la GPU en la
    # validación de ~29.000 series.
    "valid_batch_size": 512,
    "inference_windows_batch_size": 4_096,
    # Frecuencia de evaluación sobre el holdout de `TFT_VAL_SIZE`. Cada
    # validación del M5 completo cuesta ~64 s (≈200 pasos de train a 0,31
    # s/paso, H200): con 100 se iba el 67% del fit en validar (D-27).
    "val_check_steps": 200,
    # 3 evaluaciones sin mejora (600 pasos) antes de parar: evita parar en un
    # mínimo local ruidoso (análogo a LGBM_EARLY_STOPPING_ROUNDS).
    "early_stop_patience_steps": 3,
    "scaler_type": "robust",  # normaliza por ventana; robusto a picos de ventas
    # Series con historia más corta que `input_size` (altas de 2015) se rellenan.
    "start_padding_enabled": True,
}

# ─── HPO del TFT con Optuna (Sprint S4, Fase 4) ──────────────────────────────
# Solo Config. A sobre el subset FOODS_3; los ganadores se congelan para A y B
# (D-26). `src/models/tune_tft.py` escribe `TFT_TUNED_PARAMS_PATH` y
# `tft._model_params` lo lee si existe (solo las claves de `TFT_TUNED_KEYS`).
TFT_TUNING_DIR: Path = RESULTS_DIR / "tuning"
TFT_TUNING_STUDY_NAME: str = "tft_A_dev"
# Journal de archivo en vez de SQLite: 4 workers (uno por GPU) escriben a la
# vez y SQLite sobre un FS compartido/NFS se bloquea (D-27).
TFT_TUNING_JOURNAL_PATH: Path = TFT_TUNING_DIR / "tft_A_dev.journal"
TFT_TUNED_PARAMS_PATH: Path = TFT_TUNING_DIR / "tft_best_params.json"
TFT_TUNING_TRIALS_PATH: Path = TFT_TUNING_DIR / "tft_trials.csv"
TFT_TUNING_HISTORY_FIG: Path = FIGURES_DIR / "tft_tuning_history.png"
TFT_TUNING_IMPORTANCE_FIG: Path = FIGURES_DIR / "tft_tuning_param_importances.png"
# Los únicos hiperparámetros que tunea Optuna (el resto sigue en `TFT_PARAMS`).
TFT_TUNED_KEYS: tuple[str, ...] = (
    "hidden_size",
    "learning_rate",
    "dropout",
    "input_size",
)
# Pasos por trial de tuning: con val_check_steps=200 son hasta 7 validaciones
# (paciencia 3 sigue activa). Mucho menos que `TFT_PARAMS["max_steps"]`: basta
# para ordenar configuraciones, no para converger (D-27).
TFT_TUNE_MAX_STEPS: int = 1_500
TFT_TUNE_N_TRIALS: int = 32  # presupuesto total (suma de los 4 workers)
TFT_TUNE_N_WORKERS: int = 4  # uno por GPU
# MedianPruner: sin podar los 5 primeros trials ni antes del paso global 400
# (2 validaciones), para que el valor mediano sea comparable.
TFT_TUNE_PRUNER_STARTUP_TRIALS: int = 5
TFT_TUNE_PRUNER_WARMUP_STEPS: int = 400

# ─── Orquestador DL: [GATE] de S4 y evaluación única en test (Fase 5) ────────
# `src/models/run_dl.py`. En `--dev` los outputs llevan sufijo `_dev` para no
# pisar los del M5 completo (H-18).
DL_RESULTS_PATH: Path = RESULTS_DIR / "dl_results.csv"
TFT_GATE_VAL_PATH: Path = RESULTS_DIR / "tft_gate_val.json"
BOOTSTRAP_TFT_VAL_PATH: Path = RESULTS_DIR / "bootstrap_tft_val.json"
BOOTSTRAP_TFT_TEST_PATH: Path = RESULTS_DIR / "bootstrap_tft_test.json"
# Centinela de D-21: su existencia indica que el test 2016 ya se evaluó.
TEST_RESULTS_PATH: Path = RESULTS_DIR / "test_results.csv"

# ─── Reconciliación jerárquica (Sprint S5, D-30) ─────────────────────────────
# `src/reconciliation/base_ets.py` (pronósticos base de L1–L11) y
# `src/reconciliation/hierarchical_reconciliation.py` (estrategias de D-30).
# En `--dev` los pronósticos van a `forecasts_dev/` y los archivos de
# `results/`/`figures/` llevan sufijo `_dev` (H-18). Los parquet de base ETS son
# `ets_levels_{split}.parquet` dentro del directorio de pronósticos.
RECONCILIATION_ETS_SEASON_LENGTH: int = 7  # AutoETS semanal (D-30, punto 1)
RECONCILIATION_TD_AVG_DAYS: int = 365  # historia de average_proportions (D-30)
# Ensambles/configuraciones oficiales que se reconcilian: {archivo sin `_{split}`}.
RECONCILIATION_MODELS: tuple[str, ...] = (
    "lgbm_A_tweedie",
    "lgbm_B_tweedie",
    "tft_A",
    "tft_B",
)
# Orden fijo de estrategias: `base` es referencia incoherente y `bu` la
# verificación de integridad (D-30, punto 3).
RECONCILIATION_STRATEGIES: tuple[str, ...] = (
    "base",
    "bu",
    "td",
    "td_avg",
    "mint_ols",
    "mint_wls",
)
RECONCILED_DIR: Path = FORECASTS_DIR / "reconciled"
RECONCILIATION_VAL_PATH: Path = RESULTS_DIR / "reconciliation_val.csv"
# Centinela de D-21/D-30: su existencia indica que el test 2016 ya se reconcilió.
RECONCILIATION_TEST_PATH: Path = RESULTS_DIR / "reconciliation_test.csv"
BOOTSTRAP_RECONCILIATION_VAL_PATH: Path = RESULTS_DIR / "bootstrap_reconciliation_val.json"
BOOTSTRAP_RECONCILIATION_TEST_PATH: Path = (
    RESULTS_DIR / "bootstrap_reconciliation_test.json"
)
RECONCILIATION_HEATMAP_VAL_FIG: Path = FIGURES_DIR / "reconciliation_heatmap_val.png"
RECONCILIATION_HEATMAP_TEST_FIG: Path = FIGURES_DIR / "reconciliation_heatmap_test.png"

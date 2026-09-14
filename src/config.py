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
# Todo módulo debe derivar sus rutas de aquí. Ver docs/PROJECT_REFERENCE.md §4.
RAW_M5_DIR: Path = RAW_DATA_DIR / "m5"
RAW_FRED_DIR: Path = RAW_DATA_DIR / "fred"
RAW_CENSUS_DIR: Path = RAW_DATA_DIR / "census"

# ─── Paths de la capa processed (silver) — Sprint S1 ─────────────────────────
# m5_long/       : ventas en formato long, particionado year=YYYY/store_id=XX
# fred_daily     : series FRED alineadas a frecuencia diaria (lag 1 mes)
# census_retail  : ventas minoristas del Census Bureau (mensual → diario)
# feature_store/ : join de las tres fuentes — insumo de Sprint S2
M5_LONG_DIR: Path = PROCESSED_DATA_DIR / "m5_long"
M5_LONG_DEV_DIR: Path = PROCESSED_DATA_DIR / "m5_long_dev"
FRED_DAILY_PATH: Path = PROCESSED_DATA_DIR / "fred_daily.parquet"
CENSUS_DAILY_PATH: Path = PROCESSED_DATA_DIR / "census_retail_daily.parquet"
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
# Ver docs/PROJECT_REFERENCE.md — "Cobertura temporal" para la justificación.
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

# ─── US Census Bureau — Monthly Retail Trade Survey (MARTS) ──────────────────
# Fuente independiente de RSXFS. FRED es un espejo de este dato; descargarlo
# del origen permite auditar la cadena de procedencia en el manuscrito.
CENSUS_API_KEY: str | None = os.getenv("CENSUS_API_KEY")
CENSUS_API_BASE: str = "https://api.census.gov/data/timeseries/eits/marts"
CENSUS_COLUMN_PREFIX: str = "census_"

# Categorías de la MARTS a descargar. Se descartó "4400A" porque el código no
# existe en el endpoint de series de tiempo (la API responde sin esa
# categoría). También se descartó "44000" (Retail Trade total): es
# numéricamente idéntica a la serie `fred_RSXFS` ya presente en el catálogo
# FRED (correlación 1.0000, diferencia exacta 0) — incluirla junto a RSXFS
# sería colinealidad perfecta sin aportar información nueva. En su lugar se
# eligen tres categorías que sí mapean a la jerarquía de categorías del M5
# (FOODS, HOUSEHOLD, HOBBIES) y aportan señal independiente de RSXFS:
CENSUS_MARTS_CATEGORIES: dict[str, str] = {
    "4451": "Grocery Stores",  # ↔ M5 FOODS
    "452": "General Merchandise Stores",  # ↔ M5 HOUSEHOLD / formato tipo Walmart
    "722": "Food Services and Drinking Places",  # sustituto de FOODS (comer fuera)
}
CENSUS_MARTS_DATA_TYPE: str = "SM"  # Sales, monthly
CENSUS_MARTS_SEASONALLY_ADJ: str = "yes"

# ─── Indicadores FRED core (Tabla 2 del plan de disertación) ─────────────────
# Frecuencia: mensual. Alineación a diaria via forward-fill con lag de 1 mes
# para evitar look-ahead bias (información del mes t asignada desde t+1).
FRED_CORE_INDICATORS: dict[str, str] = {
    "PCE": "Personal Consumption Expenditures",
    "CPIAUCSL": "Consumer Price Index (All Urban Consumers)",
    "UNRATE": "Civilian Unemployment Rate",
    "UMCSENT": "University of Michigan Consumer Sentiment",
    "CSUSHPISA": "Case-Shiller U.S. National Home Price Index",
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
    "RETAILIMSA": "Advance Retail Sales (seasonally adjusted)",
    "PPIFIS": "PPI: Finished Goods",
    "DTWEXBGS": "US Dollar Broad Index",
}

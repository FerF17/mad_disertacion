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
MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", str(_PROJECT_ROOT / "models")))
RESULTS_DIR: Path = Path(os.getenv("RESULTS_DIR", str(_PROJECT_ROOT / "results")))
FIGURES_DIR: Path = Path(os.getenv("FIGURES_DIR", str(_PROJECT_ROOT / "figures")))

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
M5_TEST_START: str = "2016-01-01"  # Inicio del test set — NO TOCAR hasta evaluación final
M5_TEST_END: str = "2016-06-19"  # Fin del test set
M5_FORECAST_HORIZON: int = 28  # h = 28 días (especificación oficial M5)
M5_N_HIERARCHICAL_LEVELS: int = 12  # niveles de la jerarquía M5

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

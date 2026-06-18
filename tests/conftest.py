"""
Configuración global de pytest y fixtures compartidas.

Los fixtures marcados con scope='session' se instancian una sola vez
por sesión de tests — costosos de inicializar (DataFrames grandes, modelos).
"""

import numpy as np
import pandas as pd
import pytest

from src.config import M5_FORECAST_HORIZON, RANDOM_SEED


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """Generador numpy reproducible compartido por todos los tests."""
    return np.random.default_rng(RANDOM_SEED)


@pytest.fixture(scope="session")
def synthetic_daily_series(rng: np.random.Generator) -> pd.DataFrame:
    """
    DataFrame mínimo con estructura M5 para tests unitarios.
    Evita la descarga del dataset real en CI/CD.

    Estructura:
        - 10 SKUs × 365 días
        - Columnas: item_id, store_id, date, sales
    """
    n_items, n_days = 10, 365
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")
    records = []
    for i in range(n_items):
        sales = rng.integers(0, 20, size=n_days).astype(float)
        # Introducir ceros (característica crítica del M5: alta tasa de ceros)
        sales[rng.random(n_days) < 0.3] = 0.0
        for d, s in zip(dates, sales):
            records.append(
                {
                    "item_id": f"ITEM_{i:03d}",
                    "store_id": "CA_1",
                    "date": d,
                    "sales": s,
                }
            )
    return pd.DataFrame(records)


@pytest.fixture(scope="session")
def forecast_horizon() -> int:
    """Horizonte de predicción oficial del M5 Competition."""
    return M5_FORECAST_HORIZON

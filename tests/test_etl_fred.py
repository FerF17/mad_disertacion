"""Tests unitarios para src/data/etl_fred.py."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fredapi import Fred

from src.data.etl_fred import (
    download_all_series,
    download_series,
    generate_download_report,
    verify_fred_integrity,
)


def test_download_series_invalid_key() -> None:
    """Verifica que download_series retorna None con una API key inválida."""
    fred = Fred(api_key="test_invalid")
    result = download_series(fred, "CPIAUCSL", "2015-01-01", "2015-12-31")
    assert result is None


def test_verify_fred_integrity_missing_file(tmp_path: Path) -> None:
    """Verifica que verify_fred_integrity retorna False si el CSV no existe."""
    with patch("src.data.etl_fred.RAW_FRED_DIR", tmp_path):
        result = verify_fred_integrity()
    assert result is False


def test_generate_report_columns() -> None:
    """Verifica que el reporte incluye los nombres de todas las columnas."""
    df = pd.DataFrame(
        {
            "PCE": [100.0, 101.0, 102.0],
            "UNRATE": [5.0, 4.8, 4.6],
            "CPIAUCSL": [230.0, 231.0, 232.0],
        },
        index=pd.date_range("2015-01-01", periods=3, freq="MS"),
    )
    report = generate_download_report(df)
    assert "PCE" in report
    assert "UNRATE" in report
    assert "CPIAUCSL" in report


def test_download_all_series_idempotent(tmp_path: Path) -> None:
    """Verifica que download_all_series carga el CSV sin llamar a _get_fred_client."""
    df_orig = pd.DataFrame(
        {"PCE": [100.0, 101.0], "UNRATE": [5.0, 4.8]},
        index=pd.date_range("2015-01-01", periods=2, freq="MS"),
    )
    df_orig.index.name = "date"
    combined_csv = tmp_path / "fred_all_series.csv"
    df_orig.to_csv(combined_csv)

    with (
        patch("src.data.etl_fred.RAW_FRED_DIR", tmp_path),
        patch("src.data.etl_fred._get_fred_client") as mock_client,
    ):
        result = download_all_series({"PCE": "...", "UNRATE": "..."}, force=False)

    mock_client.assert_not_called()
    assert list(result.columns) == ["PCE", "UNRATE"]

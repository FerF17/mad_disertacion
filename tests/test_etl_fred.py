"""
Tests del pipeline de ingesta FRED (src/data/etl_fred.py).

Como `download_m5.py`, este módulo estaba excluido del cómputo de cobertura
"porque requiere llamadas reales a la API". La API se mockea y el resto —
idempotencia, reporte de calidad, verificación, construcción de la capa
diaria — se ejercita sin red ni FRED_API_KEY.

El test más importante de este archivo es el del caché incompleto: pedir el
catálogo extendido sobre un caché con solo las 8 series core devolvía 8
columnas en silencio, y la configuración B del diseño experimental se habría
entrenado con un vector macro truncado sin que nada lo indicara.
"""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fredapi import Fred

from src.config import FRED_CORE_INDICATORS, FRED_EXTENDED_INDICATORS
from src.data import etl_fred

# ─── Fixtures ─────────────────────────────────────────────────────────────────


def _monthly(columns: dict[str, float], periods: int = 84) -> pd.DataFrame:
    index = pd.date_range("2010-01-01", periods=periods, freq="MS")
    frame = pd.DataFrame(
        {name: [base + i for i in range(periods)] for name, base in columns.items()},
        index=index,
    )
    frame.index.name = "date"
    return frame


@pytest.fixture()
def fred_dir(tmp_path, monkeypatch):
    """Directorio FRED sintético con el catálogo core ya descargado."""
    target = tmp_path / "fred"
    target.mkdir()
    _monthly({name: 100.0 for name in FRED_CORE_INDICATORS}).to_csv(
        target / "fred_all_series.csv"
    )
    monkeypatch.setattr(etl_fred, "RAW_FRED_DIR", target)
    monkeypatch.setattr(etl_fred, "FRED_DAILY_PATH", tmp_path / "fred_daily.parquet")
    return target


# ─── Descarga de series individuales ──────────────────────────────────────────


class TestDownloadSeries:
    def test_returns_none_on_failure_instead_of_raising(self):
        """Una serie que falla no puede tumbar la descarga de las otras 19."""
        fred = Fred(api_key="test_invalid")  # pragma: allowlist secret
        assert (
            etl_fred.download_series(fred, "CPIAUCSL", "2015-01-01", "2015-12-31")
            is None
        )

    def test_names_the_series_after_its_id(self):
        class FakeFred:
            @staticmethod
            def get_series(series_id, observation_start, observation_end):
                return pd.Series(
                    [1.0, 2.0], index=pd.date_range("2015-01-01", periods=2, freq="MS")
                )

        result = etl_fred.download_series(
            FakeFred(), "UNRATE", "2015-01-01", "2015-02-01"
        )
        assert result is not None
        assert result.name == "UNRATE"


# ─── Idempotencia y caché ─────────────────────────────────────────────────────


class TestCaching:
    def test_complete_cache_avoids_the_api(self, fred_dir):
        with patch.object(etl_fred, "_get_fred_client") as client:
            result = etl_fred.download_all_series(FRED_CORE_INDICATORS, force=False)
        client.assert_not_called()
        assert set(result.columns) == set(FRED_CORE_INDICATORS)

    def test_incomplete_cache_triggers_a_fresh_download(self, fred_dir):
        """Pedir el catálogo extendido sobre un caché core debe re-descargar.

        Sin esta comprobación el caché devolvía 8 columnas en silencio y la
        configuración B del experimento habría usado un vector macro truncado.
        """
        with patch.object(etl_fred, "_get_fred_client") as client:
            client.side_effect = RuntimeError("se intentó descargar")
            with pytest.raises(RuntimeError, match="se intentó descargar"):
                etl_fred.download_all_series(FRED_EXTENDED_INDICATORS, force=False)

    def test_force_ignores_the_cache(self, fred_dir):
        with patch.object(etl_fred, "_get_fred_client") as client:
            client.side_effect = RuntimeError("se intentó descargar")
            with pytest.raises(RuntimeError):
                etl_fred.download_all_series(FRED_CORE_INDICATORS, force=True)

    def test_download_writes_combined_and_individual_files(self, tmp_path, monkeypatch):
        target = tmp_path / "fred"
        monkeypatch.setattr(etl_fred, "RAW_FRED_DIR", target)

        frame = _monthly({"PCE": 100.0, "UNRATE": 5.0})

        def fake_download(fred, series_id, start, end):
            series = frame[series_id].copy()
            series.name = series_id
            return series

        monkeypatch.setattr(etl_fred, "_get_fred_client", lambda: object())
        monkeypatch.setattr(etl_fred, "download_series", fake_download)

        result = etl_fred.download_all_series({"PCE": "x", "UNRATE": "y"}, force=True)

        assert (target / "fred_all_series.csv").exists()
        assert (target / "PCE.csv").exists()
        assert (target / "download_report.txt").exists()
        assert list(result.columns) == ["PCE", "UNRATE"]

    def test_download_raises_when_every_series_fails(self, tmp_path, monkeypatch):
        monkeypatch.setattr(etl_fred, "RAW_FRED_DIR", tmp_path / "vacio")
        monkeypatch.setattr(etl_fred, "_get_fred_client", lambda: object())
        monkeypatch.setattr(etl_fred, "download_series", lambda *a, **k: None)

        with pytest.raises(RuntimeError, match="FRED_API_KEY"):
            etl_fred.download_all_series({"PCE": "x"}, force=True)


# ─── Cliente y credenciales ───────────────────────────────────────────────────


class TestClient:
    def test_missing_api_key_raises_with_signup_url(self, monkeypatch):
        monkeypatch.setattr(etl_fred, "FRED_API_KEY", None)
        with pytest.raises(EnvironmentError, match="api_key.html"):
            etl_fred._get_fred_client()


# ─── Reporte de descarga ──────────────────────────────────────────────────────


class TestReport:
    def test_lists_every_downloaded_series(self):
        frame = _monthly({"PCE": 100.0, "UNRATE": 5.0, "CPIAUCSL": 230.0}, periods=3)
        report = etl_fred.generate_download_report(frame)
        for name in ("PCE", "UNRATE", "CPIAUCSL"):
            assert name in report

    def test_warns_about_series_with_many_nulls(self):
        """Una serie con huecos degradaría el vector macro sin avisar."""
        frame = _monthly({"PCE": 100.0}, periods=10)
        frame.loc[frame.index[:5], "PCE"] = None
        assert "ADVERTENCIA" in etl_fred.generate_download_report(frame)

    def test_no_warning_when_series_are_complete(self):
        assert "ADVERTENCIA" not in etl_fred.generate_download_report(
            _monthly({"PCE": 100.0}, periods=10)
        )


# ─── Verificación del artefacto crudo ─────────────────────────────────────────


class TestVerifyRaw:
    def test_missing_file_fails(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(etl_fred, "RAW_FRED_DIR", tmp_path)
        assert etl_fred.verify_fred_integrity() is False

    def test_complete_catalogue_passes(self, fred_dir):
        assert etl_fred.verify_fred_integrity() is True

    def test_missing_core_column_fails(self, fred_dir):
        """Falta una serie core: el catálogo mínimo del plan no se cumple."""
        frame = pd.read_csv(fred_dir / "fred_all_series.csv", index_col=0)
        frame.drop(columns=["UNRATE"]).to_csv(fred_dir / "fred_all_series.csv")
        assert etl_fred.verify_fred_integrity() is False

    def test_truncated_date_range_fails(self, fred_dir):
        """El rango debe cubrir todo el M5; si no, habría días sin macro."""
        _monthly({name: 100.0 for name in FRED_CORE_INDICATORS}, periods=12).to_csv(
            fred_dir / "fred_all_series.csv"
        )
        assert etl_fred.verify_fred_integrity() is False


# ─── Capa diaria ──────────────────────────────────────────────────────────────


class TestDailyLayer:
    def test_build_produces_prefixed_columns_and_provenance(self, fred_dir):
        daily = etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=True)
        assert "fred_PCE" in daily.columns
        assert "fred_source_month" in daily.columns
        assert etl_fred.FRED_DAILY_PATH.exists()

    def test_daily_layer_has_no_look_ahead(self, fred_dir):
        daily = etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=True)
        own_month = daily.index.to_period("M").to_timestamp()
        assert (daily["fred_source_month"] < own_month).all()

    def test_cached_daily_layer_is_reused(self, fred_dir):
        etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=True)
        mtime = etl_fred.FRED_DAILY_PATH.stat().st_mtime_ns
        etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=False)
        assert etl_fred.FRED_DAILY_PATH.stat().st_mtime_ns == mtime

    def test_cached_daily_layer_is_rebuilt_when_catalogue_grows(self, fred_dir):
        """El mismo fallo de caché ciego que en download_all_series."""
        etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=True)
        with patch.object(etl_fred, "download_all_series") as download:
            download.side_effect = RuntimeError("se intentó reconstruir")
            with pytest.raises(RuntimeError, match="se intentó reconstruir"):
                etl_fred.build_fred_daily(FRED_EXTENDED_INDICATORS, force=False)

    def test_verify_detects_missing_daily_layer(self, fred_dir):
        assert etl_fred.verify_fred_daily_integrity() is False

    def test_verify_accepts_well_formed_daily_layer(self, fred_dir):
        etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=True)
        assert etl_fred.verify_fred_daily_integrity() is True

    def test_verify_rejects_injected_look_ahead(self, fred_dir):
        """Se corrompe el Parquet para comprobar que la verificación sirve."""
        daily = etl_fred.build_fred_daily(FRED_CORE_INDICATORS, force=True)
        corrupt = daily.copy()
        corrupt["fred_source_month"] = corrupt.index.to_period("M").to_timestamp()
        corrupt.to_parquet(etl_fred.FRED_DAILY_PATH)

        assert etl_fred.verify_fred_daily_integrity() is False


# ─── Resumen ──────────────────────────────────────────────────────────────────


class TestPrintSummary:
    def test_prints_one_row_per_series(self, capsys):
        etl_fred.print_summary(_monthly({"PCE": 100.0, "UNRATE": 5.0}, periods=5))
        out = capsys.readouterr().out
        assert "PCE" in out and "UNRATE" in out

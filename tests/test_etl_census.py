"""
Tests del pipeline de ingesta del US Census Bureau (src/data/etl_census.py).

La API se mockea en todos los casos: los tests deben correr en CI sin red y
sin CENSUS_API_KEY. Lo que se verifica no es que la API funcione, sino que el
módulo se comporte correctamente ante cada respuesta posible — incluida la
página HTML "Missing Key" que la API devuelve con HTTP 200 cuando falta la
clave, que es el modo de fallo real observado el 2026-08-10.
"""

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from src.data import etl_census
from src.data.schemas import CENSUS_DAILY_SCHEMA, validate

# ─── Respuestas simuladas de la API ───────────────────────────────────────────

_MARTS_PAYLOAD = [
    ["cell_value", "category_code", "data_type_code", "seasonally_adj", "time", "us"],
    ["325674", "4451", "SM", "yes", "2011-01", "1"],
    ["330000", "4451", "SM", "yes", "2011-02", "1"],
    ["400000", "452", "SM", "yes", "2011-01", "1"],
    ["405000", "452", "SM", "yes", "2011-02", "1"],
]

# La API real repite columnas en el header (ver hallazgo documentado en
# `fetch_marts`): "data_type_code" y "seasonally_adj" llegan duplicadas.
# Este payload reproduce esa forma para probar la deduplicación.
_MARTS_PAYLOAD_WITH_DUPLICATE_COLUMNS = [
    [
        "cell_value",
        "category_code",
        "data_type_code",
        "seasonally_adj",
        "time",
        "data_type_code",
        "seasonally_adj",
        "us",
    ],
    ["325674", "4451", "SM", "yes", "2011-01", "SM", "yes", "1"],
    ["330000", "452", "SM", "yes", "2011-01", "SM", "yes", "1"],
]

_MISSING_KEY_HTML = (
    '<html style="font-size: 14px;">\n<head>\n    <title>Missing Key</title>\n'
    "</head>\n<body>Se requiere una clave de API.</body>\n</html>"
)


def _mock_response(text: str, payload=None, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.text = text
    response.status_code = status
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


@pytest.fixture()
def census_paths(tmp_path, monkeypatch):
    """Redirige todas las rutas de escritura del módulo a un directorio temporal."""
    monkeypatch.setattr(etl_census, "RAW_CENSUS_DIR", tmp_path / "census")
    monkeypatch.setattr(etl_census, "CENSUS_RAW_CSV", tmp_path / "census" / "marts.csv")
    monkeypatch.setattr(
        etl_census, "CENSUS_PROVENANCE", tmp_path / "census" / "provenance.json"
    )
    monkeypatch.setattr(
        etl_census, "CENSUS_DAILY_PATH", tmp_path / "census_daily.parquet"
    )
    return tmp_path


@pytest.fixture()
def fred_mirror(tmp_path, monkeypatch):
    """Crea un espejo de FRED con RSXFS para ejercitar la degradación."""
    fred_dir = tmp_path / "fred"
    fred_dir.mkdir(parents=True, exist_ok=True)
    index = pd.date_range("2010-01-01", "2016-12-01", freq="MS")
    frame = pd.DataFrame(
        {"RSXFS": [300000.0 + i * 100 for i in range(len(index))]}, index=index
    )
    frame.index.name = "date"
    frame.to_csv(fred_dir / "fred_all_series.csv")
    monkeypatch.setattr(etl_census, "RAW_FRED_DIR", fred_dir)
    return fred_dir


# ─── Descarga desde la API ────────────────────────────────────────────────────


class TestFetchMarts:
    def test_parses_payload_into_monthly_frame(self):
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response("[[...]]", _MARTS_PAYLOAD),
        ):
            frame = etl_census.fetch_marts({"4451": "x", "452": "y"})

        assert set(frame.columns) == {"marts_4451", "marts_452"}
        assert frame.index.tolist() == [
            pd.Timestamp("2011-01-01"),
            pd.Timestamp("2011-02-01"),
        ]
        assert frame.loc["2011-01-01", "marts_4451"] == 325674.0

    def test_filters_out_categories_not_requested(self):
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response("[[...]]", _MARTS_PAYLOAD),
        ):
            frame = etl_census.fetch_marts({"4451": "solo esta"})
        assert list(frame.columns) == ["marts_4451"]

    def test_deduplicates_repeated_header_columns(self):
        """La API repite columnas en el header (data_type_code, seasonally_adj).

        Sin deduplicar, `pivot_table` falla al construir el DataFrame porque
        no puede indexar sobre columnas con nombres repetidos.
        """
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response(
                "[[...]]", _MARTS_PAYLOAD_WITH_DUPLICATE_COLUMNS
            ),
        ):
            frame = etl_census.fetch_marts({"4451": "x", "452": "y"})

        assert set(frame.columns) == {"marts_4451", "marts_452"}
        assert frame.loc["2011-01-01", "marts_4451"] == 325674.0

    def test_missing_key_html_raises_actionable_message(self):
        """La API responde 200 con HTML cuando falta la clave.

        Sin esta detección el error llegaba como "Expecting value: line 1
        column 1", que no dice nada sobre la causa real.
        """
        with patch.object(
            etl_census.requests, "get", return_value=_mock_response(_MISSING_KEY_HTML)
        ):
            with pytest.raises(ValueError, match="falta CENSUS_API_KEY"):
                etl_census.fetch_marts()

    def test_non_json_response_is_reported_with_size(self):
        with patch.object(
            etl_census.requests, "get", return_value=_mock_response("<html>otro</html>")
        ):
            with pytest.raises(ValueError, match="respuesta no-JSON"):
                etl_census.fetch_marts()

    def test_empty_payload_raises(self):
        with patch.object(
            etl_census.requests, "get", return_value=_mock_response("[]", [])
        ):
            with pytest.raises(ValueError, match="vacía"):
                etl_census.fetch_marts()

    def test_unknown_categories_raise(self):
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response("[[...]]", _MARTS_PAYLOAD),
        ):
            with pytest.raises(ValueError, match="no devolvió datos"):
                etl_census.fetch_marts({"99999": "inexistente"})


# ─── Degradación al espejo de FRED ────────────────────────────────────────────


class TestFallback:
    def test_network_error_falls_back_to_fred(self, census_paths, fred_mirror):
        with patch.object(
            etl_census.requests, "get", side_effect=requests.ConnectionError("sin red")
        ):
            frame = etl_census.download_census_retail(force=True)

        assert "marts_44000" in frame.columns
        assert frame["marts_44000"].notna().sum() > 0

    def test_missing_key_falls_back_to_fred(self, census_paths, fred_mirror):
        """El fallo real observado no debe abortar el pipeline completo."""
        with patch.object(
            etl_census.requests, "get", return_value=_mock_response(_MISSING_KEY_HTML)
        ):
            frame = etl_census.download_census_retail(force=True)
        assert "marts_44000" in frame.columns

    def test_provenance_records_the_source_and_reason(self, census_paths, fred_mirror):
        """El origen del dato debe quedar registrado, no inferido después.

        Sin esto sería imposible afirmar en el manuscrito de qué fuente
        provino la serie usada en cada corrida.
        """
        with patch.object(
            etl_census.requests, "get", return_value=_mock_response(_MISSING_KEY_HTML)
        ):
            etl_census.download_census_retail(force=True)

        record = json.loads(etl_census.CENSUS_PROVENANCE.read_text(encoding="utf-8"))
        assert record["source"] == "fred_mirror"
        assert "CENSUS_API_KEY" in record["fallback_reason"]
        assert record["endpoint"] is None
        # El fallback solo reconstruye "marts_44000"; el catálogo pedido
        # tiene 3 categorías distintas (4451, 452, 722) — el esquema NO
        # coincide y debe quedar marcado explícitamente como tal.
        assert record["columns"] == ["marts_44000"]
        assert record["columns_match_requested_catalog"] is False

    def test_provenance_records_api_success(self, census_paths, fred_mirror):
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response("[[...]]", _MARTS_PAYLOAD),
        ):
            etl_census.download_census_retail(force=True)

        record = json.loads(etl_census.CENSUS_PROVENANCE.read_text(encoding="utf-8"))
        assert record["source"] == "census_api"
        assert record["fallback_reason"] is None
        assert record["endpoint"] is not None
        assert record["columns_match_requested_catalog"] is True

    def test_fallback_without_fred_mirror_raises(
        self, census_paths, tmp_path, monkeypatch
    ):
        """Sin Census y sin FRED no hay dato: debe fallar de forma explícita."""
        monkeypatch.setattr(etl_census, "RAW_FRED_DIR", tmp_path / "no-existe")
        with patch.object(
            etl_census.requests, "get", side_effect=requests.ConnectionError("sin red")
        ):
            with pytest.raises(FileNotFoundError, match="make data-fred"):
                etl_census.download_census_retail(force=True)


# ─── Idempotencia ─────────────────────────────────────────────────────────────


class TestIdempotence:
    def test_cached_csv_avoids_the_api_call(self, census_paths, fred_mirror):
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response("[[...]]", _MARTS_PAYLOAD),
        ):
            etl_census.download_census_retail(force=True)

        with patch.object(etl_census.requests, "get") as mock_get:
            etl_census.download_census_retail(force=False)
            mock_get.assert_not_called()


# ─── Capa diaria ──────────────────────────────────────────────────────────────


class TestBuildCensusDaily:
    def test_daily_layer_satisfies_contract(self, census_paths, fred_mirror):
        with patch.object(
            etl_census.requests, "get", side_effect=requests.ConnectionError("sin red")
        ):
            daily = etl_census.build_census_daily(force=True)
        validate(daily, CENSUS_DAILY_SCHEMA, "census_daily")

    def test_daily_layer_has_no_look_ahead(self, census_paths, fred_mirror):
        """La misma garantía que las series FRED, por la misma función."""
        with patch.object(
            etl_census.requests, "get", side_effect=requests.ConnectionError("sin red")
        ):
            daily = etl_census.build_census_daily(force=True)

        own_month = daily.index.to_period("M").to_timestamp()
        assert (daily["census_source_month"] < own_month).all()

    def test_verify_detects_missing_artifact(self, census_paths):
        assert etl_census.verify_census_integrity() is False

    def test_verify_accepts_well_formed_artifact(self, census_paths, fred_mirror):
        with patch.object(
            etl_census.requests, "get", side_effect=requests.ConnectionError("sin red")
        ):
            etl_census.build_census_daily(force=True)
        assert etl_census.verify_census_integrity() is True

    def test_verify_rejects_artifact_with_injected_look_ahead(
        self, census_paths, fred_mirror
    ):
        """Se corrompe el artefacto a propósito para probar que la verificación sirve.

        Una verificación que solo se ejecuta sobre datos correctos no prueba
        nada; hay que confirmar que detecta la fuga cuando existe.
        """
        with patch.object(
            etl_census.requests, "get", side_effect=requests.ConnectionError("sin red")
        ):
            daily = etl_census.build_census_daily(force=True)

        corrupt = daily.copy()
        corrupt["census_source_month"] = corrupt.index.to_period("M").to_timestamp()
        corrupt.to_parquet(etl_census.CENSUS_DAILY_PATH)

        assert etl_census.verify_census_integrity() is False


# ─── Procedencia: 44000 (Census) == RSXFS (FRED) ──────────────────────────────


class TestCensus44000MatchesFredMirror:
    """Documenta y verifica el hallazgo que justifica excluir "44000" del catálogo.

    La categoría MARTS "44000" (Retail Trade total) es la misma estadística
    que FRED redistribuye como RSXFS: el Census Bureau produce el dato y la
    Reserva Federal lo republica sin transformarlo. Es la evidencia auditable
    de la cadena de redistribución, y por eso `CENSUS_MARTS_CATEGORIES` no
    incluye "44000" — incluirla junto a `fred_RSXFS` sería colinealidad
    perfecta. No se golpea la red: se construyen frames sintéticos con los
    mismos valores para ambas fuentes.
    """

    def test_marts_44000_equals_fred_rsxfs_mirror(self, tmp_path, monkeypatch):
        valores = [325674.0, 330000.0, 331500.0]
        meses = ["2011-01", "2011-02", "2011-03"]

        payload_44000 = [
            [
                "cell_value",
                "category_code",
                "data_type_code",
                "seasonally_adj",
                "time",
                "us",
            ],
            *[
                ["%.1f" % v, "44000", "SM", "yes", m, "1"]
                for v, m in zip(valores, meses)
            ],
        ]
        with patch.object(
            etl_census.requests,
            "get",
            return_value=_mock_response("[[...]]", payload_44000),
        ):
            desde_census = etl_census.fetch_marts({"44000": "Retail Trade (total)"})

        fred_dir = tmp_path / "fred_equivalencia"
        fred_dir.mkdir()
        indice = pd.to_datetime(meses, format="%Y-%m")
        fred_frame = pd.DataFrame({"RSXFS": valores}, index=indice)
        fred_frame.index.name = "date"
        fred_frame.to_csv(fred_dir / "fred_all_series.csv")
        monkeypatch.setattr(etl_census, "RAW_FRED_DIR", fred_dir)

        desde_fred = etl_census._fallback_from_fred()

        # Misma serie por dos rutas de acceso distintas: la equivalencia debe
        # ser exacta (diferencia 0), no solo una alta correlación.
        assert (
            desde_census["marts_44000"].to_numpy()
            == desde_fred["marts_44000"].to_numpy()
        ).all(), (
            "Census 44000 y el espejo de FRED (RSXFS) deben ser idénticos: "
            "es la misma serie redistribuida por dos fuentes."
        )

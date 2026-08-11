"""
Tests de la regla anti look-ahead (riesgo R07 de la matriz de riesgos).

R07 está clasificado como riesgo ALTO porque una fuga de información en el
pipeline macro invalidaría la totalidad del experimento: el modelo con
covariables FRED parecería superar al baseline simplemente por conocer el
futuro, y H₁ se confirmaría por un artefacto metodológico.

La estrategia de estos tests es construir series mensuales donde el valor de
cada mes es un identificador único de ese mes. Así, para cualquier fecha
diaria, el valor observado revela sin ambigüedad de qué mes proviene, y una
fuga se vuelve directamente detectable en lugar de tener que inferirse.
"""

import pandas as pd
import pytest

from src.config import FRED_ALIGN_LAG_MONTHS
from src.data.align import LookAheadError, monthly_to_daily, to_monthly

# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def traceable_monthly() -> pd.DataFrame:
    """Serie mensual cuyo valor codifica el mes: 2011-03 → 201103.0.

    Con esta construcción, leer el valor de un día basta para saber de qué mes
    salió; no hace falta comparar contra nada más.
    """
    index = pd.date_range("2010-01-01", "2016-12-01", freq="MS")
    values = [d.year * 100 + d.month for d in index]
    return pd.DataFrame({"TRACE": values}, index=index, dtype="float64")


def _expected_source(date: pd.Timestamp, lag: int) -> float:
    """Codificación del mes que debería alimentar a `date` con rezago `lag`."""
    source = (date.to_period("M") - lag).to_timestamp()
    return float(source.year * 100 + source.month)


# ─── La regla se cumple para toda fecha ───────────────────────────────────────


class TestNoLookAhead:
    def test_every_day_uses_a_strictly_earlier_month(self, traceable_monthly):
        """Ningún día puede alimentarse de su propio mes ni de uno posterior."""
        daily = monthly_to_daily(traceable_monthly, "2011-01-29", "2016-06-19")
        own_month = daily.index.to_period("M").to_timestamp()
        assert (daily["source_month"] < own_month).all()

    def test_value_matches_the_lagged_month_exactly(self, traceable_monthly):
        """Se verifica el valor, no solo la columna de procedencia.

        La procedencia podría ser correcta y el join estar desalineado; este
        test compara el dato efectivamente asignado contra el esperado.
        """
        daily = monthly_to_daily(traceable_monthly, "2011-01-29", "2016-06-19")
        expected = [_expected_source(d, FRED_ALIGN_LAG_MONTHS) for d in daily.index]
        assert daily["TRACE"].tolist() == expected

    def test_first_day_of_month_is_not_leaked(self, traceable_monthly):
        """Caso borde: el día 1 es donde un forward-fill ingenuo falla.

        Un `reindex(...).ffill()` sobre un índice mensual asignaría al
        2011-02-01 el valor de febrero, porque ese día coincide exactamente
        con la marca temporal del mes. Ahí es donde se filtra el futuro.
        """
        daily = monthly_to_daily(traceable_monthly, "2011-02-01", "2011-02-28")
        assert daily.loc["2011-02-01", "TRACE"] == 201101.0
        assert daily.loc["2011-02-01", "source_month"] == pd.Timestamp("2011-01-01")

    def test_last_day_of_month_uses_the_same_source(self, traceable_monthly):
        """Todo el mes comparte fuente: el dato no cambia a mitad de mes."""
        daily = monthly_to_daily(traceable_monthly, "2011-02-01", "2011-02-28")
        assert daily["TRACE"].nunique() == 1

    def test_source_changes_exactly_at_month_boundary(self, traceable_monthly):
        daily = monthly_to_daily(traceable_monthly, "2011-02-27", "2011-03-02")
        assert daily.loc["2011-02-28", "TRACE"] == 201101.0
        assert daily.loc["2011-03-01", "TRACE"] == 201102.0

    def test_leap_day_is_covered(self, traceable_monthly):
        """2012-02-29 existe en el M5 y debe recibir el valor de enero 2012."""
        daily = monthly_to_daily(traceable_monthly, "2012-02-01", "2012-03-01")
        assert daily.loc["2012-02-29", "TRACE"] == 201201.0

    def test_larger_lag_reaches_further_back(self, traceable_monthly):
        """El rezago es parametrizable para poder endurecer el criterio."""
        daily = monthly_to_daily(
            traceable_monthly, "2011-06-01", "2011-06-30", lag_months=3
        )
        assert daily["TRACE"].unique().tolist() == [201103.0]


# ─── La regla no se puede desactivar por accidente ────────────────────────────


class TestRuleCannotBeBypassed:
    def test_zero_lag_is_rejected(self, traceable_monthly):
        """Un rezago de 0 es look-ahead directo y debe fallar, no advertir."""
        with pytest.raises(LookAheadError, match="todavía no se ha publicado"):
            monthly_to_daily(
                traceable_monthly, "2011-01-29", "2011-12-31", lag_months=0
            )

    def test_negative_lag_is_rejected(self, traceable_monthly):
        with pytest.raises(LookAheadError):
            monthly_to_daily(
                traceable_monthly, "2011-01-29", "2011-12-31", lag_months=-1
            )

    def test_duplicated_months_are_rejected(self):
        """Meses duplicados producirían filas espurias en el join."""
        index = pd.to_datetime(["2011-01-01", "2011-01-15"])
        frame = pd.DataFrame({"TRACE": [1.0, 2.0]}, index=index)
        with pytest.raises(LookAheadError, match="duplicados"):
            monthly_to_daily(frame, "2011-02-01", "2011-02-28")

    def test_naive_forward_fill_would_fail_this_suite(self, traceable_monthly):
        """Documenta el error que la implementación evita.

        Se reproduce aquí el forward-fill ingenuo para dejar constancia de que
        sí filtra el futuro. Si alguien "simplificara" el módulo a un reindex
        con ffill, los tests anteriores empezarían a fallar por esta razón.
        """
        naive = traceable_monthly.reindex(
            pd.date_range("2011-02-01", "2011-02-28", freq="D")
        ).ffill()
        assert (
            naive.loc["2011-02-01", "TRACE"] == 201102.0
        ), "el forward-fill ingenuo asigna al día 1 el valor de su propio mes"


# ─── Normalización de frecuencias ─────────────────────────────────────────────


class TestToMonthly:
    def test_monthly_series_is_unchanged(self, traceable_monthly):
        """Sobre una serie ya mensual la operación es la identidad."""
        result = to_monthly(traceable_monthly)
        assert result["TRACE"].tolist() == traceable_monthly["TRACE"].tolist()

    def test_daily_series_collapses_to_monthly_mean(self):
        """Las series diarias de FRED (VIXCLS, T10Y2Y…) se promedian por mes."""
        index = pd.date_range("2011-01-01", "2011-02-28", freq="D")
        frame = pd.DataFrame({"VIXCLS": [10.0] * 31 + [20.0] * 28}, index=index)
        monthly = to_monthly(frame)
        assert len(monthly) == 2
        assert monthly.loc["2011-01-01", "VIXCLS"] == 10.0
        assert monthly.loc["2011-02-01", "VIXCLS"] == 20.0

    def test_output_is_indexed_at_first_day_of_month(self):
        index = pd.date_range("2011-01-31", "2011-03-31", freq="ME")
        frame = pd.DataFrame({"X": [1.0, 2.0, 3.0]}, index=index)
        monthly = to_monthly(frame)
        assert monthly.index[0] == pd.Timestamp("2011-01-01")

    def test_mixed_frequency_frame_is_unified(self, traceable_monthly):
        """Series mensuales y diarias conviven tras el resampleo.

        Es el caso real del catálogo extendido: 16 series mensuales y 4
        diarias en el mismo DataFrame.
        """
        index = pd.date_range("2010-01-01", "2016-12-31", freq="D")
        daily_series = pd.DataFrame({"VIXCLS": 15.0}, index=index)
        mixed = daily_series.join(traceable_monthly, how="outer")
        monthly = to_monthly(mixed)
        assert monthly["VIXCLS"].notna().all()
        assert monthly["TRACE"].notna().all()


# ─── Cobertura y valores faltantes ────────────────────────────────────────────


class TestCoverage:
    def test_days_without_source_month_are_null_not_dropped(self):
        """Si falta el mes de origen, el día queda nulo pero no desaparece.

        Descartar filas alteraría el número de observaciones del feature store
        y desalinearía el join con el M5.
        """
        frame = pd.DataFrame({"TRACE": [1.0]}, index=pd.to_datetime(["2011-05-01"]))
        daily = monthly_to_daily(frame, "2011-01-01", "2011-12-31")
        assert len(daily) == 365
        assert daily["TRACE"].isna().sum() > 0

    def test_provenance_column_is_last(self, traceable_monthly):
        """El orden facilita leer el artefacto: indicadores y luego el origen."""
        daily = monthly_to_daily(
            traceable_monthly, "2011-01-29", "2011-12-31", prefix="fred_"
        )
        assert daily.columns[-1] == "source_month"
        assert daily.columns[0] == "fred_TRACE"

    def test_prefix_is_applied_to_indicators_only(self, traceable_monthly):
        daily = monthly_to_daily(
            traceable_monthly,
            "2011-01-29",
            "2011-12-31",
            prefix="fred_",
            provenance_col="fred_source_month",
        )
        assert "fred_TRACE" in daily.columns
        assert "fred_source_month" in daily.columns
        assert "fred_fred_source_month" not in daily.columns

    def test_index_is_named_date(self, traceable_monthly):
        daily = monthly_to_daily(traceable_monthly, "2011-01-29", "2011-12-31")
        assert daily.index.name == "date"

    def test_range_is_continuous_with_no_gaps(self, traceable_monthly):
        daily = monthly_to_daily(traceable_monthly, "2011-01-29", "2016-06-19")
        expected = pd.date_range("2011-01-29", "2016-06-19", freq="D")
        assert daily.index.equals(expected)

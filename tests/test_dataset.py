"""
Tests del ensamblado del dataset de modelado (Sprint S3, `src/models/dataset.py`).

El par de tests más importante de esta suite (`TestMacroModelLagDiscriminant`)
es el que demuestra que la corrección de H-09 hace algo real: se verifica la
MISMA aserción de disponibilidad macro a horizonte, una vez CON
`apply_macro_model_lag` (debe pasar) y una vez SIN él, sobre el `features_final`
crudo de S2 (debe fallar). Es el mismo patrón que `TestScalerLeakDiscriminant`
en `test_macro_selection.py`: una verificación que solo se prueba sobre datos
ya corregidos no demuestra que sirva para nada.

El resto de la suite audita las configuraciones A/B/C del diseño experimental
(§4.4 del plan maestro) contra el registro real y el artefacto real de
selección macro (`results/macro_feature_selection.json`) — sin reconstruir
ningún Parquet: `resolve_feature_specs`/`resolve_feature_columns` son
metadatos puros, no requieren leer `features_final/`.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from src.config import (
    CENSUS_COLUMN_PREFIX,
    CENSUS_MARTS_CATEGORIES,
    FEATURES_FINAL_DEV_DIR,
    MODEL_TRAIN_START_EFFECTIVE,
)
from src.features.build_features import load_features_final
from src.features.registry import SALES_SPECS
from src.features.temporal import CausalityError, FeatureSpec
from src.models import dataset, splits

_DEV_ARTIFACT_MISSING_REASON = (
    f"requiere el artefacto real de desarrollo en {FEATURES_FINAL_DEV_DIR} "
    "('python -m src.features.build_features --dev'); no se commitea al repo "
    "(data/processed/ está en .gitignore)"
)

# ─── Fixtures: frame macro sintético con estructura de escalón mensual ────────

# Rango elegido para cubrir, con margen, las 13 ventanas de `validation_windows()`
# (Jan-2015 .. Dec-2015): el target month más antiguo que necesita el rezago de
# modelado (2 meses) es 2014-11-01 (para las primeras fechas de enero-2015),
# alcanzable desde fechas de diciembre-2014 bajo el rezago de S2 (1 mes) — de
# ahí que el frame sintético arranque en 2014-12-01, no en 2015-01-01.
_FRAME_START = date(2014, 12, 1)
_FRAME_END = date(2015, 12, 31)
_MACRO_COLUMNS = (
    "fred_TOTALSL",
    "fred_UNRATE",
    "fred_TOTALSL_z",
    "fred_TOTALSL_yoy",
    "fred_UNRATE_z",
    "fred_UNRATE_yoy",
)
_SERIES = (("FOODS_1", "CA_1"), ("FOODS_2", "CA_1"), ("FOODS_1", "CA_2"))


@pytest.fixture()
def synthetic_macro_frame() -> pl.DataFrame:
    """`features_final`-like: varias series × un escalón macro mensual real.

    `macro_source_month` reproduce la regla de S2 (`FRED_ALIGN_LAG_MONTHS=1`):
    el valor de cada fecha proviene del mes anterior. Los valores macro son
    una función determinista del mes de origen, solo para poder distinguir
    entre meses en las aserciones (no se usa su magnitud).
    """
    dates = pl.date_range(_FRAME_START, _FRAME_END, "1d", eager=True)
    calendar = pl.DataFrame({"date": dates}).with_columns(
        pl.col("date")
        .dt.truncate("1mo")
        .dt.offset_by("-1mo")
        .alias("macro_source_month")
    )
    month_idx = (
        calendar["macro_source_month"].dt.year() * 12
        + calendar["macro_source_month"].dt.month()
    ).cast(pl.Float64)
    calendar = calendar.with_columns(
        [
            month_idx.alias("fred_TOTALSL"),
            (month_idx * 0.1).alias("fred_UNRATE"),
            (month_idx * 2.0).alias("fred_TOTALSL_z"),
            (month_idx * 0.2).alias("fred_TOTALSL_yoy"),
            (month_idx * 3.0).alias("fred_UNRATE_z"),
            (month_idx * 0.3).alias("fred_UNRATE_yoy"),
        ]
    )

    series = pl.DataFrame(
        {
            "item_id": [s[0] for s in _SERIES],
            "store_id": [s[1] for s in _SERIES],
        }
    )
    return series.join(calendar, how="cross")


# ─── El par discriminante: H-09 hace algo real ────────────────────────────────


class TestMacroModelLagDiscriminant:
    def test_macro_model_lag_makes_every_horizon_day_available(
        self, synthetic_macro_frame
    ):
        """CON `apply_macro_model_lag`, la macro de cada día del horizonte de
        cada ventana de validación ya estaba publicada en el origen."""
        lagged = dataset.apply_macro_model_lag(synthetic_macro_frame.lazy())
        assert (
            dataset.assert_macro_available_at_origin(
                lagged, splits.validation_windows()
            )
            is None
        )

    def test_without_the_model_lag_the_macro_is_not_available_at_the_origin(
        self, synthetic_macro_frame
    ):
        """La MISMA aserción, sobre el frame crudo de S2 (sin el rezago de
        modelado), debe FALLAR: si no fallara, `apply_macro_model_lag` no
        estaría corrigiendo nada y el test anterior no demostraría nada.

        Concretamente: la segunda ventana de validación tiene origen a fines
        de enero de 2015 y un horizonte que cruza a febrero; bajo el solo
        rezago de S2 (1 mes), los días de febrero reciben la macro de enero,
        publicada el propio 1 de febrero — después del origen.
        """
        with pytest.raises(dataset.DatasetError, match="H-09"):
            dataset.assert_macro_available_at_origin(
                synthetic_macro_frame.lazy(), splits.validation_windows()
            )


class TestApplyMacroModelLag:
    def test_preserves_row_count_and_leaves_no_nulls_in_the_modeling_window(
        self, synthetic_macro_frame
    ):
        out = dataset.apply_macro_model_lag(synthetic_macro_frame.lazy()).collect()
        assert out.height == synthetic_macro_frame.height

        within_2015 = out.filter(pl.col("date") >= date(2015, 1, 1))
        for col in _MACRO_COLUMNS:
            assert within_2015[col].null_count() == 0, (
                f"'{col}' tiene nulos dentro de la ventana de modelado tras "
                "aplicar el rezago macro"
            )

    def test_updates_the_provenance_column_to_the_new_source_month(
        self, synthetic_macro_frame
    ):
        out = dataset.apply_macro_model_lag(synthetic_macro_frame.lazy()).collect()
        row = out.filter(
            (pl.col("item_id") == "FOODS_1")
            & (pl.col("store_id") == "CA_1")
            & (pl.col("date") == date(2015, 3, 15))
        ).row(0, named=True)
        # date=2015-03-15 -> target_source_month = mes(2015-03) - 2 = 2015-01-01
        assert row["macro_source_month"] == date(2015, 1, 1)

    def test_raises_without_a_provenance_column(self):
        frame = pl.DataFrame({"date": [date(2015, 1, 1)], "fred_UNRATE": [1.0]})
        with pytest.raises(dataset.DatasetError, match="macro_source_month"):
            dataset.apply_macro_model_lag(frame.lazy())

    def test_raises_without_any_macro_column(self):
        frame = pl.DataFrame(
            {"date": [date(2015, 1, 1)], "macro_source_month": [date(2014, 12, 1)]}
        )
        with pytest.raises(dataset.DatasetError, match="columnas macro"):
            dataset.apply_macro_model_lag(frame.lazy())


# ─── Configuraciones A/B/C: tamaño, anidamiento, familia H1/H28 ───────────────


_H1_NAMES = frozenset(spec.name for spec in SALES_SPECS if spec.family == "H1")


class TestFeatureConfigSizesAndNesting:
    def test_config_a_has_the_expected_size(self):
        # 14 H28 + 12 calendario + sell_price_available + sell_price + snap
        # + 7 categóricas = 36
        assert len(dataset.resolve_feature_columns("A")) == 36

    def test_config_b_has_the_expected_size(self):
        # A (36) + 46 columnas macro derivadas (23 crudas x 2 sufijos)
        assert len(dataset.resolve_feature_columns("B")) == 82

    def test_config_c_has_the_expected_size(self):
        # A (36) + 4 columnas (2 crudas del artefacto real x 2 sufijos)
        assert len(dataset.resolve_feature_columns("C")) == 40

    def test_configurations_are_nested(self):
        cols_a = set(dataset.resolve_feature_columns("A"))
        cols_b = set(dataset.resolve_feature_columns("B"))
        cols_c = set(dataset.resolve_feature_columns("C"))
        assert cols_a <= cols_c <= cols_b, (
            "se esperaba cols(A) ⊂ cols(C) ⊂ cols(B): las tres "
            "configuraciones deben compartir el mismo núcleo A"
        )


class TestHorizonSafetyGate:
    def test_feature_config_rejects_the_h1_family(self, monkeypatch):
        """Inyectar una spec H1 en cualquier config debe hacer que
        `resolve_feature_columns` lance `CausalityError` — es lo que impide
        que una feature insegura a horizonte se cuele e infle el [GATE] de S3."""
        bad_spec = FeatureSpec(
            name="sales_lag_1",
            source="sales",
            stat="lag",
            window=1,
            offset=1,
            dtype=pl.Int16,
            family="H1",
            rationale="spec inyectada por el test",
        )
        original = dataset.resolve_feature_specs

        def _with_bad_spec(config: str) -> list[FeatureSpec]:
            return [*original(config), bad_spec]

        monkeypatch.setattr(dataset, "resolve_feature_specs", _with_bad_spec)

        with pytest.raises(CausalityError):
            dataset.resolve_feature_columns("A")

    @pytest.mark.parametrize("config", ["A", "B", "C"])
    def test_no_configuration_contains_an_h1_column(self, config):
        columns = set(dataset.resolve_feature_columns(config))
        offending = columns & _H1_NAMES
        assert not offending, f"config {config} contiene columnas H1: {offending}"


class TestRegimeFlagsAreNeverModelInputs:
    @pytest.mark.parametrize("config", ["A", "B", "C"])
    def test_regime_flags_are_never_model_inputs(self, config):
        columns = set(dataset.resolve_feature_columns(config))
        offending = columns & set(dataset.REGIME_FLAG_COLUMNS)
        assert not offending, (
            f"config {config} incluye bandera(s) de régimen como input: "
            f"{offending} (D-13: solo deben filtrar filas, nunca ser input)"
        )

    def test_sell_price_available_is_the_only_flag_that_is_a_model_input(self):
        columns = set(dataset.resolve_feature_columns("A"))
        assert "sell_price_available" in columns
        assert "is_active" not in columns
        assert "has_full_history" not in columns


class TestConfigCReadsThePersistedArtifact:
    def test_config_c_columns_come_from_the_persisted_artifact(self, monkeypatch):
        """Monkeypatchear el JSON debe cambiar la Config. C: si el resultado
        no cambiara, `config_c_columns` estaría hardcodeado en vez de leído."""
        fake_selection = {"config_c_columns": ["fred_PCE"]}
        monkeypatch.setattr(dataset, "load_selection", lambda: fake_selection)

        columns = set(dataset.resolve_feature_columns("C"))
        assert "fred_PCE_z" in columns
        assert "fred_PCE_yoy" in columns
        # Los nombres del artefacto REAL (fred_TOTALSL/fred_UNRATE) ya no
        # deberían aparecer: la función leyó el artefacto parcheado, no una
        # lista fija en el código.
        assert "fred_TOTALSL_z" not in columns
        assert "fred_UNRATE_z" not in columns

    def test_real_persisted_config_c_matches_the_committed_artifact(self):
        """Sin parchear nada: la Config. C real usa exactamente las 2
        covariables elegibles del artefacto commiteado (ver H-08)."""
        columns = set(dataset.resolve_feature_columns("C"))
        for expected in (
            "fred_TOTALSL_z",
            "fred_TOTALSL_yoy",
            "fred_UNRATE_z",
            "fred_UNRATE_yoy",
        ):
            assert expected in columns


@pytest.mark.skipif(
    not FEATURES_FINAL_DEV_DIR.exists(), reason=_DEV_ARTIFACT_MISSING_REASON
)
class TestAllConfigurationsShareTheSameTrainingWindow:
    """D-14 existe para que A/B/C compartan una única ventana de train: si
    alguna configuración "optimizara" arrancando antes que las otras (p. ej.
    porque no necesita el warm-up macro de H-09), la tabla comparativa del
    Cap. 4 confundiría el efecto del modelo con el del tamaño del training
    set — exactamente lo que D-14 existe para evitar. Se verifica sobre el
    artefacto real de desarrollo, no sobre datos sintéticos: es la interacción
    entre `MODEL_TRAIN_START_EFFECTIVE` (D-14 + H-09) y el filtro real de
    `load_modeling_frame` la que se quiere cazar, no la lógica aislada.
    """

    def test_all_configurations_share_the_same_training_window(self):
        min_dates = {}
        for config in ("A", "B", "C"):
            lazy = dataset.load_modeling_frame("train", config, dev=True)
            min_dates[config] = lazy.select(pl.col("date").min()).collect().item()

        assert len(set(min_dates.values())) == 1, (
            f"las tres configuraciones deberían compartir el mismo primer "
            f"día de entrenamiento, pero difieren: {min_dates} — D-14 exige "
            "una única ventana para que la tabla comparativa del Cap. 4 no "
            "confunda el efecto del modelo con el del tamaño del training set"
        )
        expected_start = date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE)
        for config, min_date in min_dates.items():
            assert min_date == expected_start, (
                f"config {config}: primer día de train = {min_date}, se "
                f"esperaba MODEL_TRAIN_START_EFFECTIVE={expected_start}"
            )

    def test_none_of_the_configurations_raises_on_the_null_check(self):
        """Confirma que H-09 + MODEL_TRAIN_START_EFFECTIVE resuelven la
        interacción reportada: ninguna config debe lanzar `DatasetError` por
        nulos macro en la ventana de train."""
        for config in ("A", "B", "C"):
            dataset.load_modeling_frame("train", config, dev=True).collect()


# ─── Las columnas declaradas existen de verdad en el artefacto ────────────────


@pytest.mark.skipif(
    not FEATURES_FINAL_DEV_DIR.exists(), reason=_DEV_ARTIFACT_MISSING_REASON
)
class TestDeclaredColumnsExistInTheArtifact:
    """Una configuración que declara columnas inexistentes entrena sin ellas.

    Es el fallo más peligroso del sprint porque no se parece a un fallo: el
    nombre de las columnas Census se reconstruye a mano en varios módulos, y
    el nombre canónico lleva un infijo `marts_` que se añade en un módulo
    distinto (`etl_census.py` renombra a `marts_{código}`, `monthly_to_daily`
    antepone `census_`). Reconstruirlo como `census_{código}` producía seis
    columnas fantasma en la Config. B —el brazo de tratamiento de H₁— que se
    descartaban en silencio: B declaraba 82 columnas y el frame entregaba 76,
    sin ningún error. H₁ se habría medido sin las 3 series del Census, que es
    justo lo que H-05 añadió para tener una fuente independiente de FRED.

    Estos tests comparan contra el ARTEFACTO REAL, no contra otra lista
    generada por el mismo código: comparar dos listas construidas con la misma
    regla equivocada habría pasado igual.
    """

    def test_every_declared_column_exists_in_the_real_artifact(self):
        lazy = load_features_final(base_dir=FEATURES_FINAL_DEV_DIR)
        available = set(lazy.collect_schema().names())

        for config in ("A", "B", "C"):
            declared = dataset.resolve_feature_columns(config)
            missing = [c for c in declared if c not in available]
            assert not missing, (
                f"config {config}: {len(missing)} columna(s) declaradas no "
                f"existen en features_final: {missing}. El modelo entrenaría "
                "sin ellas y la configuración no sería la que el diseño "
                "experimental declara."
            )

    def test_config_b_includes_the_three_census_series(self):
        """H-05 añadió las 3 categorías Census precisamente para que el vector
        macro tuviera una fuente independiente de FRED. Si desaparecen de la
        Config. B, H₁ deja de poner a prueba lo que dice poner a prueba."""
        declared = set(dataset.resolve_feature_columns("B"))

        for category in CENSUS_MARTS_CATEGORIES:
            for suffix in ("_z", "_yoy"):
                column = f"{CENSUS_COLUMN_PREFIX}marts_{category}{suffix}"
                assert column in declared, (
                    f"la Config. B no incluye {column!r}: el vector macro "
                    "'completo' estaría incompleto y H-05 quedaría sin efecto"
                )

    def test_load_modeling_frame_raises_on_a_phantom_column(self, monkeypatch):
        """Contraparte discriminante: el guard debe LANZAR, no descartar en
        silencio. Sin este test, el test anterior solo demostraría que hoy los
        nombres cuadran, no que un fallo futuro se detectaría."""
        real = dataset.resolve_feature_columns

        def _with_phantom(config: str) -> list[str]:
            return [*real(config), "columna_que_no_existe"]

        monkeypatch.setattr(dataset, "resolve_feature_columns", _with_phantom)

        with pytest.raises(dataset.DatasetError, match="no existen en el artefacto"):
            dataset.load_modeling_frame("val", "A", dev=True)


# ─── `is_active` filtra en train, nunca en evaluación ─────────────────────────


@pytest.mark.skipif(
    not FEATURES_FINAL_DEV_DIR.exists(), reason=_DEV_ARTIFACT_MISSING_REASON
)
class TestIsActiveFiltersOnlyTheTrainingSplit:
    """D-13 define `is_active` como criterio para EXCLUIR FILAS DE
    ENTRENAMIENTO, nunca como input del modelo. Aplicarla también a val/test
    es un error distinto y más grave: el WRMSSE pondera y escala sobre TODAS
    las series-día del horizonte (definición oficial del M5), así que
    descartar filas al predecir haría que cada modelo se evaluara sobre un
    conjunto ligeramente distinto y las cifras del Cap. 4 dejarían de ser
    comparables entre sí.

    El fallo era silencioso: no lanzaba, no dejaba nulos, solo devolvía menos
    filas. Se detectó porque `verify_forecasts` exige el conteo exacto
    `n_series × n_días`, y en el subset dev faltaban 13.704 filas de
    2.993.172. Sin esa verificación de conteo, habría llegado al Cap. 4.
    """

    def test_validation_split_keeps_every_series_day_of_the_window(self):
        lazy = dataset.load_modeling_frame("val", "A", dev=True)
        frame = lazy.select(["item_id", "store_id", "date"]).collect()

        n_series = frame.select(["item_id", "store_id"]).unique().height
        n_days = frame.select("date").unique().height

        assert frame.height == n_series * n_days, (
            f"validación devolvió {frame.height:,} filas, pero el producto "
            f"cartesiano serie×día es {n_series * n_days:,} "
            f"({n_series:,} series × {n_days:,} días). Un déficit aquí "
            "significa que algún filtro está descartando series-día del "
            "horizonte de evaluación: el WRMSSE dejaría de ser comparable "
            "entre modelos."
        )

    def test_training_split_does_drop_inactive_rows(self):
        """Contraparte discriminante: en train el filtro SÍ debe actuar. Si
        este test pasara con el filtro desactivado, el test anterior no
        demostraría nada — solo que nadie filtra nunca."""
        lazy = dataset.load_modeling_frame("train", "A", dev=True)
        frame = lazy.select(["item_id", "store_id", "date"]).collect()

        n_series = frame.select(["item_id", "store_id"]).unique().height
        n_days = frame.select("date").unique().height

        assert frame.height < n_series * n_days, (
            "train debería descartar las filas anteriores a la introducción "
            f"del ítem en su tienda (D-13), pero devolvió el producto "
            f"cartesiano completo ({frame.height:,} filas) — el filtro "
            "`is_active == 1` no está actuando donde sí debe."
        )


class TestInvalidInputsAreRejected:
    def test_resolve_feature_specs_rejects_an_unknown_config(self):
        with pytest.raises(dataset.DatasetError):
            dataset.resolve_feature_specs("Z")

    def test_load_modeling_frame_rejects_an_unknown_split(self):
        with pytest.raises(dataset.DatasetError):
            dataset.load_modeling_frame("bogus_split", "A")


# ─── Codificación categórica ────────────────────────────────────────────────────


class TestEncodeCategoricals:
    def _base_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "item_id": ["FOODS_1", "FOODS_2", "FOODS_1", "FOODS_3"],
                "store_id": ["CA_1", "CA_1", "CA_2", "CA_2"],
                "dept_id": ["FOODS_1", "FOODS_2", "FOODS_1", "FOODS_3"],
                "cat_id": ["FOODS", "FOODS", "FOODS", "FOODS"],
                "state_id": ["CA", "CA", "CA", "CA"],
                "event_name_1": [None, "Christmas", None, None],
                "event_type_1": [None, "Religious", None, None],
            }
        )

    def test_encoding_is_deterministic_and_alphabetical(self):
        frame = self._base_frame()
        _, mapping = dataset.encode_categoricals(frame)
        assert mapping["item_id"] == {"FOODS_1": 0, "FOODS_2": 1, "FOODS_3": 2}
        assert mapping["store_id"] == {"CA_1": 0, "CA_2": 1}

    def test_categorical_encoding_is_identical_across_configurations(self):
        """El mapeo no debe depender de qué otras columnas (A/B/C) acompañen
        a las categóricas: si difiriera, el mismo entero significaría una
        categoría distinta según la configuración entrenada."""
        frame_a = self._base_frame().with_columns(pl.lit(1.0).alias("sales_lag_28"))
        frame_b = self._base_frame().with_columns(pl.lit(2.0).alias("fred_UNRATE_z"))

        encoded_a, mapping_a = dataset.encode_categoricals(frame_a)
        encoded_b, mapping_b = dataset.encode_categoricals(frame_b)

        assert mapping_a == mapping_b
        for col in dataset.CATEGORICAL_COLUMNS:
            if col in encoded_a.columns:
                assert encoded_a[col].to_list() == encoded_b[col].to_list()

    def test_null_categories_are_preserved_as_null(self):
        frame = self._base_frame()
        encoded, _ = dataset.encode_categoricals(frame)
        assert encoded["event_name_1"].null_count() == 3

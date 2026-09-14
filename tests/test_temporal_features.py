"""
Tests de las features causales de `sales` (Sprint S2, `src/features/temporal.py`).

Esta suite cubre un riesgo análogo a R07 (look-ahead bias en la capa macro),
pero en la capa de features de la serie endógena, donde el efecto de una
fuga es más directo: si `sales_lag_1` contuviera y(t), o si un `.over()`
olvidado mezclara dos series contiguas, el modelo "predeciría" con acceso
parcial a la respuesta y las tablas comparativas de RMSSE/WRMSSE del
Cap. 4 quedarían infladas sin que nada en el pipeline lo señale — ni un
error, ni un nulo de más, ni un conteo de filas distinto.

La estrategia, igual que en `test_align.py`, es construir una serie
`sales(t) = d` donde el valor codifica su propio origen: cualquier feature
tiene entonces una forma cerrada exacta, y una fuga (o un `.over()` mal
puesto) se vuelve observable en el VALOR, no solo en metadatos derivados.
"""

from __future__ import annotations

import polars as pl
import pytest

from src.config import M5_FORECAST_HORIZON, SERIES_KEYS
from src.features.registry import SALES_SPECS
from src.features.temporal import (
    CausalityError,
    FeatureSpec,
    assert_horizon_safe,
    assert_series_ordered,
    causal_expr,
)

# ─── Fixtures ──────────────────────────────────────────────────────────────────

_N_DAYS = 400  # > warmup de sales_lag_365 (365) + margen para observar valores


@pytest.fixture()
def traceable_sales() -> pl.DataFrame:
    """Dos series donde `sales(t) = d`: toda feature tiene forma cerrada.

    `d` va de 0 a `_N_DAYS - 1` en cada serie, en el mismo orden de filas
    (item_id, store_id, d) que exige `assert_series_ordered`. Con
    `sales(t) = d`, `sales_lag_k` en el día d vale exactamente `d - k`, y los
    estadísticos rolling tienen forma cerrada porque la ventana es siempre un
    tramo de enteros consecutivos.
    """
    days = list(range(_N_DAYS))
    frame = pl.DataFrame(
        {
            "item_id": ["FOODS_1"] * _N_DAYS + ["FOODS_2"] * _N_DAYS,
            "store_id": ["CA_1"] * _N_DAYS + ["CA_2"] * _N_DAYS,
            "d": days + days,
            "sales": days + days,
        }
    ).with_columns(pl.col("d").cast(pl.Int16), pl.col("sales").cast(pl.Int16))
    return frame


def _spec(name: str) -> FeatureSpec:
    """Recupera un `FeatureSpec` del registro por nombre, para tests puntuales."""
    (spec,) = [s for s in SALES_SPECS if s.name == name]
    return spec


def _materialize(frame: pl.DataFrame, specs: list[FeatureSpec]) -> pl.DataFrame:
    return frame.with_columns([causal_expr(spec) for spec in specs])


# ─── Fórmula cerrada por familia ───────────────────────────────────────────────


class TestClosedFormValues:
    """Con sales(t) = d, cada familia de feature tiene un valor exacto."""

    def test_traceable_sales_give_exact_lag_and_rolling_values(self, traceable_sales):
        out = _materialize(traceable_sales, SALES_SPECS)
        row = out.filter((pl.col("item_id") == "FOODS_1") & (pl.col("d") == 40)).row(
            0, named=True
        )

        d = 40
        assert row["sales_lag_1"] == d - 1
        assert row["sales_lag_7"] == d - 7
        assert row["sales_lag_14"] == d - 14
        assert row["sales_lag_28"] == d - 28
        assert row["sales_lag_365"] is None  # d=40 < warmup de lag_365 (365)

        # roll_mean_7 (offset=1): media de d-7..d-1 = d - 4
        assert row["sales_roll_mean_7"] == pytest.approx(d - 4)
        # roll_q25_7 (offset=1): cuartil 25 (interpolación lineal) de 7
        # enteros consecutivos = d - 7 + 1.5 = d - 5.5
        assert row["sales_roll_q25_7"] == pytest.approx(d - 5.5)
        # roll_std_7 (offset=1): desviación muestral (ddof=1) de 7 enteros
        # consecutivos, constante para cualquier ventana de 7 consecutivos
        assert row["sales_roll_std_7"] == pytest.approx(2.160247, abs=1e-5)

        # roll_mean_7_h28 (offset=28): media de (d-34)..(d-28) = d - 31
        assert row["sales_roll_mean_7_h28"] == pytest.approx(d - 31)

    def test_null_before_warmup_and_non_null_after(self, traceable_sales):
        """El primer valor no nulo aparece exactamente en `d = warmup`."""
        spec = _spec("sales_roll_mean_7")  # offset=1, window=7 -> warmup=7
        out = _materialize(traceable_sales, [spec])
        series = out.filter(pl.col("item_id") == "FOODS_1").sort("d")
        assert series[spec.name][spec.warmup - 1] is None
        assert series[spec.name][spec.warmup] is not None


# ─── Causalidad verificada por intervención ───────────────────────────────────


class TestCausalityByIntervention:
    """Perturbar sales(t) es la prueba más directa de que f(t) no depende de y(t)."""

    def test_perturbing_sales_at_t_never_changes_a_feature_at_t(self, traceable_sales):
        """Alterar un único día y verificar el efecto exacto sobre cada feature.

        La perturbación anula (`None`) `sales` en un único día t, en vez de
        sustituirlo por otro entero. Un valor numérico distinto no sirve como
        sonda universal: para `q25`/`q75`, reemplazar un valor por un outlier
        extremo puede no mover el rango intercuartílico si el outlier cae en
        el extremo del ranking de la ventana (p. ej. sigue siendo el máximo),
        de modo que la "primera fila afectada" dejaría de coincidir con
        `t + min_available_lag` sin que eso indique ningún problema de
        causalidad. Anular el valor no tiene ese punto ciego: con
        `min_samples=spec.window`, CUALQUIER ventana que contenga un nulo
        produce un resultado nulo, sin importar la posición ni el
        estadístico. Así, para cada spec: (a) ninguna fila con
        d <= t (en particular la propia fila t) cambia, y (b) la primera
        fila afectada es exactamente t + min_available_lag. Esto valida la
        regla causal Y el metadato del que depende `assert_horizon_safe`.
        """
        t = 100
        perturbed = traceable_sales.with_columns(
            pl.when((pl.col("item_id") == "FOODS_1") & (pl.col("d") == t))
            .then(None)
            .otherwise(pl.col("sales"))
            .alias("sales")
        )

        baseline_out = _materialize(traceable_sales, SALES_SPECS).sort(
            "item_id", "store_id", "d"
        )
        perturbed_out = _materialize(perturbed, SALES_SPECS).sort(
            "item_id", "store_id", "d"
        )

        for spec in SALES_SPECS:
            base_series = baseline_out.filter(pl.col("item_id") == "FOODS_1")[spec.name]
            pert_series = perturbed_out.filter(pl.col("item_id") == "FOODS_1")[
                spec.name
            ]
            # La perturbación solo puede convertir un valor numérico en nulo,
            # nunca al revés: por eso alcanza con comparar "is_null".
            diffs = [
                d
                for d in range(_N_DAYS)
                if (base_series[d] is None) != (pert_series[d] is None)
            ]
            assert t not in diffs, (
                f"{spec.name}: la fila t={t} cambió al perturbar sales(t), "
                "es decir, la feature depende de la observación que el "
                "modelo debe predecir"
            )
            expected_first = t + spec.min_available_lag
            if diffs:
                assert min(diffs) == expected_first, (
                    f"{spec.name}: la primera fila afectada fue "
                    f"{min(diffs)}, se esperaba {expected_first} "
                    f"(t + min_available_lag)"
                )

    def test_zero_offset_is_rejected(self, traceable_sales):
        bad = FeatureSpec(
            name="sales_bad",
            source="sales",
            stat="lag",
            window=1,
            offset=0,
            dtype=pl.Int16,
            family="H1",
            rationale="spec inválido para test",
        )
        with pytest.raises(CausalityError, match="y\\(t\\)"):
            causal_expr(bad)

    def test_negative_offset_is_rejected(self, traceable_sales):
        bad = FeatureSpec(
            name="sales_bad",
            source="sales",
            stat="lag",
            window=1,
            offset=-1,
            dtype=pl.Int16,
            family="H1",
            rationale="spec inválido para test",
        )
        with pytest.raises(CausalityError):
            causal_expr(bad)


# ─── La feature nunca cruza el límite entre series ────────────────────────────


class TestFeaturesNeverCrossASeriesBoundary:
    def test_features_never_cross_a_series_boundary(self):
        """Un `.over()` olvidado no altera nulos ni conteos: solo el valor.

        Dos series contiguas en el orden de filas con rangos de valores
        disjuntos (A: 0-100, B: 10000-10100). La comprobación no es "el valor
        cae en un rango esperado" —std, por ejemplo, es invariante a la
        escala y no delataría nada— sino algo más fuerte: el resultado de B
        calculado junto a A debe ser IDÉNTICO, fila a fila, al resultado de B
        calculado en soledad. Si `causal_expr` no agrupara por SERIES_KEYS,
        las primeras filas de B arrastrarían cola de A y esta igualdad se
        rompería exactamente en esas filas iniciales.
        """
        n = 101
        series_a = pl.DataFrame(
            {
                "item_id": ["FOODS_1"] * n,
                "store_id": ["CA_1"] * n,
                "d": list(range(n)),
                "sales": list(range(n)),
            }
        )
        series_b = pl.DataFrame(
            {
                "item_id": ["FOODS_2"] * n,
                "store_id": ["CA_2"] * n,
                "d": list(range(n)),
                "sales": list(range(10000, 10000 + n)),
            }
        )
        combined = pl.concat([series_a, series_b]).with_columns(
            pl.col("d").cast(pl.Int16), pl.col("sales").cast(pl.Int16)
        )
        isolated_b = series_b.with_columns(
            pl.col("d").cast(pl.Int16), pl.col("sales").cast(pl.Int16)
        )

        combined_out = _materialize(combined, SALES_SPECS).filter(
            pl.col("item_id") == "FOODS_2"
        )
        isolated_out = _materialize(isolated_b, SALES_SPECS)

        for spec in SALES_SPECS:
            combined_values = combined_out[spec.name].to_list()
            isolated_values = isolated_out[spec.name].to_list()
            assert combined_values == isolated_values, (
                f"{spec.name}: la serie B calculada junto a A difiere de la "
                "misma serie calculada en soledad — .over(SERIES_KEYS) no "
                "se está aplicando y hay contaminación entre series"
            )


# ─── Orden de filas ────────────────────────────────────────────────────────────


class TestOrderPrecondition:
    def test_unsorted_input_is_rejected_instead_of_producing_wrong_lags(
        self, traceable_sales
    ):
        """Barajar el frame dentro de una serie debe fallar, no dar lags mudos."""
        shuffled = traceable_sales.filter(pl.col("item_id") == "FOODS_1").sample(
            fraction=1.0, shuffle=True, seed=7
        )
        with pytest.raises(CausalityError, match="ordenad"):
            assert_series_ordered(shuffled)

    def test_sorted_input_passes(self, traceable_sales):
        assert_series_ordered(traceable_sales) is None

    def test_naive_rolling_would_fail_this_suite(self, traceable_sales):
        """Documenta el error que `causal_expr` evita al exigir `shift` primero.

        Se reproduce aquí un `rolling_mean` SIN el `shift` previo. Si alguien
        "simplificara" `causal_expr` quitando el shift (por ejemplo, para
        "ahorrar una operación"), los tests de causalidad de esta suite
        empezarían a fallar por esta razón exacta: la ventana pasaría a
        incluir y(t).
        """
        naive = traceable_sales.with_columns(
            pl.col("sales")
            .rolling_mean(window_size=7, min_samples=7)
            .over(SERIES_KEYS)
            .alias("naive_roll_mean_7")
        )
        row = naive.filter((pl.col("item_id") == "FOODS_1") & (pl.col("d") == 40)).row(
            0, named=True
        )
        # media de d-6..d = 40 - 3 = 37, en vez de d-4=36: incluye y(t)
        assert row["naive_roll_mean_7"] == pytest.approx(
            40 - 3
        ), "el rolling sin shift incluye y(t) en su propia ventana"


# ─── Metadatos: min_available_lag, warmup, nulos ──────────────────────────────


class TestSpecMetadata:
    def test_min_available_lag_matches_the_offset(self):
        for spec in SALES_SPECS:
            assert spec.min_available_lag == spec.offset

    def test_warmup_matches_offset_plus_window_minus_one(self):
        for spec in SALES_SPECS:
            assert spec.warmup == spec.offset + spec.window - 1

    def test_null_count_equals_warmup_per_series(self, traceable_sales):
        """Con min_samples=window, los nulos son exactamente n_series * warmup.

        No "al menos": exactamente. Un min_samples=1 dejaría estadísticos "a
        medias" que no son nulos pero tampoco son una ventana completa, y
        este conteo dejaría de cuadrar.
        """
        n_series = traceable_sales.select(SERIES_KEYS).unique().height
        out = _materialize(traceable_sales, SALES_SPECS)
        for spec in SALES_SPECS:
            n_nulls = out[spec.name].is_null().sum()
            assert n_nulls == n_series * spec.warmup, (
                f"{spec.name}: se esperaban {n_series * spec.warmup} nulos "
                f"({n_series} series x warmup={spec.warmup}), hubo {n_nulls}"
            )


# ─── assert_horizon_safe ───────────────────────────────────────────────────────


class TestAssertHorizonSafe:
    def test_assert_horizon_safe_rejects_h1_features(self):
        h1_specs = [s for s in SALES_SPECS if s.family == "H1"]
        with pytest.raises(CausalityError):
            assert_horizon_safe(h1_specs, horizon=M5_FORECAST_HORIZON)

    def test_assert_horizon_safe_accepts_h28_features(self):
        h28_specs = [s for s in SALES_SPECS if s.family == "H28"]
        assert assert_horizon_safe(h28_specs, horizon=M5_FORECAST_HORIZON) is None

    def test_assert_horizon_safe_exempts_known_and_mask_families(self):
        exempt = [
            FeatureSpec(
                name="wday",
                source="calendar",
                stat="lag",
                window=1,
                offset=1,
                dtype=pl.Int8,
                family="known",
                rationale="calendario, conocido a futuro",
            ),
            FeatureSpec(
                name="is_snap",
                source="calendar",
                stat="lag",
                window=1,
                offset=1,
                dtype=pl.Int8,
                family="mask",
                rationale="bandera SNAP",
            ),
        ]
        assert assert_horizon_safe(exempt, horizon=M5_FORECAST_HORIZON) is None

    def test_assert_horizon_safe_message_names_the_offending_features(self):
        h1_specs = [s for s in SALES_SPECS if s.family == "H1"]
        with pytest.raises(CausalityError, match="sales_lag_1"):
            assert_horizon_safe(h1_specs, horizon=M5_FORECAST_HORIZON)


# ─── El registro genera exactamente el catálogo esperado ─────────────────────


class TestRegistry:
    def test_registry_has_29_specs(self):
        assert len(SALES_SPECS) == 29

    def test_names_are_unique(self):
        names = [s.name for s in SALES_SPECS]
        assert len(names) == len(set(names))

    def test_all_offsets_are_at_least_one(self):
        assert all(spec.offset >= 1 for spec in SALES_SPECS)

    def test_family_h28_iff_min_available_lag_covers_the_horizon(self):
        """Para H1/H28: family == "H28" si y solo si min_available_lag >= h."""
        for spec in SALES_SPECS:
            is_h28 = spec.family == "H28"
            covers_horizon = spec.min_available_lag >= M5_FORECAST_HORIZON
            assert is_h28 == covers_horizon, (
                f"{spec.name}: family={spec.family} pero "
                f"min_available_lag={spec.min_available_lag} "
                f"(horizonte={M5_FORECAST_HORIZON})"
            )

    def test_all_specs_are_valid_causal_expressions(self, traceable_sales):
        """Ningún spec del registro debe lanzar CausalityError al construirse."""
        _materialize(traceable_sales, SALES_SPECS)  # no debe lanzar

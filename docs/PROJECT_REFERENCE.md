# Referencia Técnica del Proyecto

**Última actualización:** 2026-09-13
**Sprint actual:** S2 — Feature Engineering (**funcionalmente completo**)
**Próximo sprint:** S3 — Modelos Baseline

> Nota de estado: todo el trabajo de S2 descrito en este documento está en el
> working tree del repositorio, verificado y en verde (`make test`,
> `make features-check`), pero **sin commitear todavía** — el último commit en
> `git log` sigue siendo `63fef92` (S1, 2026-08-10). El commit de cierre de S2
> es una decisión del tesista, no de este documento.

Documento de estado y handoff: qué existe, cómo funciona y qué falta. El
*porqué* de cada decisión y los hallazgos que afectan al diseño experimental
están en [DECISIONS.md](DECISIONS.md).

---

## 1. Qué es este proyecto

Disertación de Maestría en Ciencia de Datos de Fernando Escobar. Investiga si
incorporar indicadores macroeconómicos del Federal Reserve Economic Data (FRED)
mejora la capacidad predictiva de modelos de series de tiempo sobre el M5
Walmart Dataset (30.490 SKUs × 1.941 días).

**Hipótesis H₁:** un Temporal Fusion Transformer enriquecido con variables FRED
reduce significativamente el WRMSSE frente a un baseline sin covariables
exógenas (p < 0.05, bootstrap pareado, B = 1.000).

El entregable final cubre ETL, feature engineering, entrenamiento de seis
modelos, reconciliación jerárquica y una API REST de inferencia.

---

## 2. Estado actual

### Completado

| Sprint | Entregables |
|--------|-------------|
| **S0** | Entorno reproducible, estructura del repo, descarga y verificación del M5, catálogo FRED, EDA inicial |
| **S1** | Contratos de datos, ETL M5, capa macro alineada, Census Bureau, Feature Store base, reporte de calidad |
| **S2** | Census corregido (bug + categorías alineadas al M5), capa gold `features_final/` (132 columnas), selección macro MI/CCF sin fuga, escalador z-score train-only, catálogo de features generado, notebooks 02/03, 336 tests / 83,33% cobertura |

### Artefactos de datos disponibles

| Ruta | Filas / tamaño | Descripción |
|------|----------------|-------------|
| `data/raw/m5/` | 476 MB, 5 CSV | M5 crudo con checksums MD5 |
| `data/raw/fred/` | 20 series | Series macro 2010-01 → 2016-12 |
| `data/raw/census/` | 3 series (`4451`, `452`, `722`) | MARTS, fuente `census_api` (ver `provenance.json` — H-05/H-02 cerrados) |
| `data/processed/m5_long/` | 59.181.090 · 89 MB | Ventas long + calendario + precio |
| `data/processed/m5_long_dev/` | 15.974.430 | Subset `FOODS_3` — confirmado en disco (ver H-06) |
| `data/processed/fred_daily.parquet` | 1.969 × 20 | Macro alineada con rezago de 1 mes |
| `data/processed/census_retail_daily.parquet` | 1.969 × 3 | Census alineado igual, 3 categorías |
| `data/processed/feature_store/` | 59.181.090 × 42 · ~313 MB | Capa base *silver* (42 tras el fix de Census: 20 `fred_*` + 3 `census_*`) |
| `data/processed/feature_store_dev/` | — | Subset dev de la capa base — confirmado en disco (ver H-06) |
| `data/processed/features_final/` | **59.181.090 × 132 · ~2,0 GB, 60 Parquet** | Capa gold de S2 — lags, rolling, calendario, banderas, macro z-score/YoY |
| `data/processed/features_final_dev/` | — | Subset dev de la capa gold |
| `results/data_quality_report.html` | 15 KB | Auditoría del feature store |
| `results/macro_scaler.json` | 23 columnas | Escalador z-score (train-only, `train_end=2014-12-31`, `ddof=0`, `n_days=1433`) |
| `results/macro_feature_selection.json` | 23 indicadores | Selección MI/CCF (`n_months=48`), `config_c_columns`, `config_c_deficit` (ver H-07/H-08) |
| `results/macro_selection_matrix.csv` | 23 × 16 × 3 | Matriz completa de MI/CCF por serie agregada y transformación |
| `docs/feature_catalog.md` | 242 líneas, 90 columnas | Catálogo generado (no editar a mano) — `python -m src.features.catalog` |

### Métricas verificadas

- Reconstrucción completa desde cero: **40,4 s** (criterio de aceptación: < 30 min)
- Look-ahead bias: **0 fugas en 59.181.090 filas** (capa base) + verificación V1/V2/V3 sobre `features_final/` (endógena y macro)
- Suite de tests: **336 tests**, **83,33% de cobertura** sin exclusiones
- Conteo exacto del M5: 30.490 × 1.941 = 59.181.090 ✓ (verificado también en `features_final/`, 132 columnas)
- `features_final/` verificado end-to-end con `--check-only`: V1 (nulos exactos), V2 (recomputación numpy), V3 (cota causal + R07 tras re-particionado), contrato pandera y composición idéntica a la capa base — todo OK

### Pendientes que bloquean sprints futuros

| Pendiente | Bloquea | Referencia |
|-----------|---------|------------|
| Decidir el test set definitivo (143 días vs. recuperar 28 días de `M5-methods`) | S3 | H-01 (no bloquea S2 — ver aclaración en DECISIONS.md) |
| Revisión cruzada de R07 con el director (incluida su vertiente endógena, S2) | S3 | D-02, D-12 |
| Validar con el director: ventana canónica `d ≥ 366`, bandera `is_active`, categorías Census, déficit de Config. C (2 de 10 columnas) | S3 | D-13, D-14, H-05, H-08 — ver `INFORME_AVANCE_DIRECTOR.md` |
| Re-baseline del cronograma S3–S8 | S3 | Decisión #9 de S2, ver `INFORME_AVANCE_DIRECTOR.md` |

**Resueltos en S2** (ya no bloquean nada): `CENSUS_API_KEY` solicitada y funcionando
(H-02 cerrado); rezago macro confirmado en 1 mes (D-03); subset dev confirmado en
disco (H-06).

---

## 3. Arquitectura del pipeline de datos

Tres capas, con un contrato formal en cada frontera:

```
   raw (bronze)                processed (silver)              features_final (gold)
   ─────────────               ──────────────────              ─────────────────────
   m5/*.csv          ─┐
   fred/*.csv         ├──►  m5_long/          ─┐
   census/*.csv      ─┘     fred_daily.parquet ├──►  feature_store/  ──►  lags, rolling,
                            census_daily...   ─┘      (42 cols, S1)       calendario,
                                                                          banderas,
                                                                          macro z-score/YoY
                                                                          (132 cols, S2)
```

La selección macro (MI/CCF, Config. C) y el escalador z-score se ajustan
**exclusivamente sobre train** y se persisten como artefactos auditables
(`results/macro_scaler.json`, `results/macro_feature_selection.json`) antes de
construir `features_final/`, para que S3/S4 los lean en vez de re-derivarlos.

**Regla de oro del proyecto:** ningún módulo lee variables de entorno salvo
`src/config.py`, y ningún artefacto se escribe sin validarse contra su contrato
en `src/data/schemas.py`.

### Flujo de ejecución

```bash
make data          # descarga M5 (Kaggle) + FRED    → data/raw/
make etl-m5        # wide → long particionado       → m5_long/
make etl-fred-daily# alineación anti look-ahead     → fred_daily.parquet
make etl-census    # MARTS (source: census_api)     → census_retail_daily.parquet
make feature-store # join de las tres capas         → feature_store/ (42 cols)
make quality-report# auditoría                      → results/*.html
# make etl-all encadena las cinco últimas (S1)

make macro-selection # MI + CCF sin fuga, solo train → results/macro_feature_selection.json
make macro-scaler    # z-score, solo train            → results/macro_scaler.json
make features         # capa gold                     → features_final/ (132 cols)
make features-check   # V1/V2/V3 + contrato            sobre features_final/
make feature-catalog  # catálogo generado              → docs/feature_catalog.md
# make features-all encadena las cinco últimas (S2)
```

---

## 4. `src/config.py` — la columna vertebral

Único punto de entrada de configuración. Ningún otro módulo llama a
`load_dotenv` ni lee `os.getenv`.

### Paths por capa

| Constante | Valor |
|-----------|-------|
| `RAW_M5_DIR` / `RAW_FRED_DIR` / `RAW_CENSUS_DIR` | `data/raw/<fuente>/` |
| `M5_LONG_DIR` / `M5_LONG_DEV_DIR` | `data/processed/m5_long[_dev]/` |
| `FRED_DAILY_PATH` / `CENSUS_DAILY_PATH` | `data/processed/*.parquet` |
| `FEATURE_STORE_DIR` / `FEATURE_STORE_DEV_DIR` | `data/processed/feature_store[_dev]/` |
| `FEATURES_FINAL_DIR` / `FEATURES_FINAL_DEV_DIR` | `data/processed/features_final[_dev]/` — **S2** |
| `MACRO_SCALER_PATH` / `MACRO_SELECTION_PATH` | `results/macro_scaler.json` / `results/macro_feature_selection.json` — **S2, se commitean** |
| `MACRO_SELECTION_MATRIX_PATH` / `FEATURE_CATALOG_PATH` | `results/macro_selection_matrix.csv` / `docs/feature_catalog.md` — **S2** |
| `DATA_QUALITY_REPORT_PATH` | `results/data_quality_report.html` |
| `PARQUET_PARTITION_KEYS` | `("year", "store_id")` |

`.gitignore` ignora `results/*` por defecto (son artefactos regenerables); se
añadieron tres excepciones explícitas (`!results/macro_scaler.json`,
`!results/macro_feature_selection.json`, `!results/macro_selection_matrix.csv`)
precisamente porque estos tres SÍ deben commitearse — S3/S4 los leen como
insumo fijo en vez de re-derivar la selección o el escalador. El resto de
`results/` (reportes HTML, resúmenes) sigue sin versionarse.

### Splits temporales (fijos — no modificar)

| Constante | Valor | Nota |
|-----------|-------|------|
| `M5_TRAIN_END` | `2014-12-31` | |
| `M5_VAL_START` / `M5_VAL_END` | `2015-01-01` / `2015-12-31` | Solo para HPO |
| `M5_TEST_START` | `2016-01-01` | |
| `M5_TEST_END` | `2016-06-19` | Especificación oficial M5 |
| `M5_FORECAST_HORIZON` | `28` | Horizonte oficial |
| `M5_N_HIERARCHICAL_LEVELS` | `12` | |

### Cobertura real de los datos (añadido en S1 — ver H-01)

| Constante | Valor | Significado |
|-----------|-------|-------------|
| `M5_DAY_ONE` | `2011-01-29` | `d_1` |
| `M5_SALES_END` | `2016-05-22` | `d_1941` — **último día con ventas observadas** |
| `M5_SALES_LAST_D` | `1941` | |
| `M5_CALENDAR_END` | `2016-06-19` | `d_1969` — fin de `calendar.csv` |
| `M5_N_SERIES` | `30490` | |

`calendar.csv` cubre 1.969 días pero las ventas solo llegan a `d_1941`: los
últimos 28 días son el conjunto de evaluación oculto del M5. **Usar
`M5_SALES_END`, no `M5_TEST_END`, para acotar datos observados.**

### Alineación macro y Census

| Constante | Valor |
|-----------|-------|
| `FRED_ALIGN_LAG_MONTHS` | `1` |
| `FRED_COLUMN_PREFIX` / `CENSUS_COLUMN_PREFIX` | `fred_` / `census_` |
| `CENSUS_API_BASE` | `https://api.census.gov/data/timeseries/eits/marts` |
| `CENSUS_MARTS_CATEGORIES` | `4451` (Grocery), `452` (General Merchandise), `722` (Food Services) — corregido en S2, ver H-05 |
| `DEV_SUBSET_DEPT` | `FOODS_3` |

### Catálogo FRED — 20 series

**Core (8):** `PCE`, `CPIAUCSL`, `UNRATE`, `UMCSENT`, `CSUSHPISA`, `TOTALSL`,
`RSXFS`, `INDPRO`.

**Extendidas (+12):** `DSPIC96`, `HOUST`, `M2SL`, `T10Y2Y`, `VIXCLS`,
`DCOILWTICO`, `USEPUINDXD`, `JTSJOL`, `ISRATIO`, `RETAILIMSA`, `PPIFIS`,
`DTWEXBGS`.

Cinco de ellas (`T10Y2Y`, `VIXCLS`, `DCOILWTICO`, `USEPUINDXD`, `DTWEXBGS`) son
de **frecuencia diaria**; `align.to_monthly()` las promedia por mes.

### Constantes de feature engineering — Sprint S2

| Constante | Valor | Nota |
|-----------|-------|------|
| `SERIES_KEYS` | `("item_id", "store_id")` | Clave de serie para todo `.over()` |
| `FEATURE_LAGS` | `(1, 7, 14, 28, 365)` | |
| `FEATURE_ROLLING_WINDOWS` | `(7, 14, 28)` | |
| `FEATURE_ROLLING_STATS` | `("mean", "std", "q25", "q75")` | |
| `FEATURE_HORIZON_SAFE_OFFSET` | `28` (= `M5_FORECAST_HORIZON`) | Offset de la familia H28 — ver D-12 |
| `FEATURE_WARMUP_DAYS` | `365` (= `max(FEATURE_LAGS)`) | |
| `MODEL_TRAIN_START` | `"2012-01-29"` (`d_366`) | Ventana canónica única para todos los modelos — ver D-14 |
| `MACRO_TOP_K` | `10` | Tamaño nominal de la Config. C — ver H-08 (obtiene 2, no 10) |
| `MACRO_MI_N_NEIGHBORS` | `3` | k del estimador KSG |
| `MACRO_CCF_MAX_LAG` | `12` (meses) | |
| `MACRO_SELECTION_BOOTSTRAP` | `200` réplicas, bloques de 12 meses | Moving block, no i.i.d. |
| `MACRO_PERMUTATION_REPS` | `400` | Test de significancia por permutación en bloques |
| `MACRO_SIGNIFICANCE_ALPHA` | `0.05` | Sin corrección por comparaciones múltiples (declarado como limitación) |
| `MACRO_ZSCORE_DDOF` | `0` | Explícito: polars usa `ddof=1`, scikit-learn usa `ddof=0` |

El n efectivo de la selección macro es **48 meses** (todo el rango de train
2011-01 → 2014-12), no las 59,2 M filas del feature store — ver H-07.

---

## 5. `src/data/schemas.py` — contratos de datos

Los contratos se declaran **antes** de escribir las transformaciones: el ETL
debe producir exactamente lo especificado, no validarse a posteriori.

| Contrato | Motor | Artefacto |
|----------|-------|-----------|
| `CALENDAR_SCHEMA` | polars | `calendar.csv` normalizado |
| `SELL_PRICES_SCHEMA` | polars | `sell_prices.csv` |
| `FRED_MONTHLY_SCHEMA` | pandas | `fred_all_series.csv` |
| `M5_LONG_SCHEMA` | polars | `m5_long/` |
| `FRED_DAILY_SCHEMA` | pandas | `fred_daily.parquet` |
| `CENSUS_DAILY_SCHEMA` | pandas | `census_retail_daily.parquet` |
| `feature_store_schema()` | polars | `feature_store/` (dinámico) |
| `features_final_schema()` | polars | `features_final/` (dinámico, **S2**) — extiende `feature_store_schema()` y genera las columnas derivadas desde `src/features/registry.py`, `strict=True, coerce=True` |

Los artefactos de alto volumen usan `pandera.polars`; las series macro,
pequeñas, `pandera.pandas`.

**`validate(df, schema, name, sample=N)`** valida y lanza `SchemaValidationError`
con el reporte de fallos. El muestreo hace viable validar 59 M de filas: una
muestra de 50.000 detecta cualquier error sistemático de tipos o de join a una
fracción del coste.

`M5_LONG_SCHEMA` y `feature_store_schema()` declaran **`strict=True`**: una
columna de más falla la validación. Es lo que impide que el feature engineering
de S2 contamine la capa base.

---

## 6. `src/data/align.py` — la regla anti look-ahead

Única implementación de la mitigación de R07. **Auditar aquí y solo aquí.**

```
mes_fuente(t) = mes(t) − FRED_ALIGN_LAG_MONTHS
```

| Función | Qué hace |
|---------|----------|
| `to_monthly(frame)` | Unifica frecuencias: `resample("MS").mean()`. Identidad sobre series ya mensuales |
| `monthly_to_daily(monthly, start, end, lag_months, prefix, provenance_col)` | Expande a diaria con rezago; añade la columna de procedencia |
| `LookAheadError` | Se lanza con `lag_months < 1`, meses duplicados, o si el resultado violara la regla |

La condición `mes_fuente(t) < mes(t)` se cumple por construcción **incluido el
día 1 de cada mes**, que es donde un `reindex().ffill()` ingenuo filtraría el
futuro. Hay un test que reproduce ese forward-fill ingenuo para dejar
constancia de que sí falla.

---

## 7. Módulos de datos

### `download_m5.py` — descarga e integridad

Idempotente. Verificación en dos niveles: existencia + tamaño mínimo, y
comparación de MD5 contra `checksums_md5.txt`. Soporta tokens clásicos
(`kaggle.json`) y tokens `KGAT_` (cabecera Bearer).

```bash
python -m src.data.download_m5 [--check-only] [--force]
```

### `etl_m5.py` — wide → long particionado

| Función | Qué hace |
|---------|----------|
| `load_calendar()` | Normaliza `calendar.csv`, convierte `d` de `"d_123"` a `123` |
| `build_store_frame(store_id, calendar, depts)` | Tabla long de una tienda |
| `write_store_partitions(frame, store_id, out_dir)` | Escribe `year=YYYY/store_id=XX/` |
| `run_etl(out_dir, depts, stores, force, expect_full)` | Pipeline completo |
| `verify_integrity(out_dir, expect_full)` | Conteo exacto, días, nulos |
| `load_m5_long(years, stores, base_dir)` | **Lectura para sprints posteriores** |

```bash
python -m src.data.etl_m5 [--dev] [--dept FOODS_3] [--stores CA_1,TX_2] [--check-only] [--force]
```

Notas de implementación: `Int16` forzado en el parseo de las 1.941 columnas de
día (sin esto polars infiere `Int64` y cuadruplica la memoria); el join con
precios es **LEFT** deliberadamente, porque un ítem sin precio publicado
conserva sus filas con `sell_price` nulo — un INNER descartaría ~19% de las
filas y el histórico de ventas cero previo a su introducción.

### `etl_fred.py` — series macro y capa diaria

| Función | Qué hace |
|---------|----------|
| `download_all_series(indicators, force)` | Descarga idempotente; **verifica que el caché cubra el catálogo pedido** |
| `build_fred_daily(indicators, force, lag_months)` | Capa diaria alineada, validada y persistida |
| `verify_fred_integrity()` | Columnas core y cobertura mensual del CSV crudo |
| `verify_fred_daily_integrity()` | Contrato + ausencia de look-ahead sobre el Parquet |

```bash
python -m src.data.etl_fred [--extended] [--daily] [--check-only] [--force]
```

### `etl_census.py` — US Census Bureau (MARTS)

Descarga desde el origen (tres categorías: `4451` Grocery, `452` General
Merchandise, `722` Food Services — alineadas al M5, ver H-05) con
**degradación al espejo de FRED** (`RSXFS`) si la API falla. La fuente
efectivamente usada se registra en `data/raw/census/provenance.json`, para que
el origen del dato nunca sea ambiguo al redactar los resultados.

```bash
python -m src.data.etl_census [--check-only] [--force]
```

Desde 2026 la API exige `CENSUS_API_KEY` (H-02, cerrado en S2: la clave está
configurada en `.env`). Un segundo bug, independiente de la clave, hacía que
`fetch_marts` enviara `time` dentro del parámetro `get` — la API respondía
`HTTP 400 unknown variable 'time'`; corregido en S2 (H-05). Con clave y sin el
bug, `provenance.json` registra `"source": "census_api"` en el camino normal.

### `build_feature_store.py` — el join

| Función | Qué hace |
|---------|----------|
| `load_macro_layer()` | Combina FRED + Census; **verifica que compartan rezago** |
| `resolve_snap()` | Colapsa `snap_CA/TX/WI` según `state_id` |
| `build_feature_store(out_dir, source_dir, force, expect_full)` | Pipeline completo |
| `verify_integrity(out_dir, expect_full)` | Conteo, nulos macro, look-ahead **tras el join** |
| `load_feature_store(years, stores, base_dir)` | **Lectura para S2–S6** |

```bash
python -m src.data.build_feature_store [--dev] [--check-only] [--force]
```

### `quality_report.py` — auditoría en HTML

Genera `results/data_quality_report.html`, autocontenido (sin CSS ni scripts
externos). Secciones: condiciones bloqueantes, cobertura por split,
distribución de la tasa de ceros, nulos clasificados en esperados/inesperados,
y estadísticos de las covariables macro.

```bash
python -m src.data.quality_report [--dev] [--open]
```

**Nota (S2):** los 9 módulos CLI de datos y features (`etl_m5.py`,
`etl_fred.py`, `etl_census.py`, `download_m5.py`, `build_feature_store.py`,
`quality_report.py`, `build_features.py`, `scaling.py`, `macro_selection.py`)
reconfiguran `sys.stdout`/`sys.stderr` a UTF-8 en su bloque
`if __name__ == "__main__":` antes de imprimir los símbolos `✓✗→─` que ya
usaban en logs — corrige un `UnicodeEncodeError` en consolas Windows con
codepage cp1252.

---

## 8. `src/features/` — módulos de feature engineering (Sprint S2)

Construyen, sobre `feature_store/`, la capa gold `features_final/` (132
columnas). Único lugar del proyecto donde puede aparecer un `shift` o un
`rolling_*` sobre `sales` es `temporal.py::causal_expr`.

| Módulo | Qué hace |
|--------|----------|
| `temporal.py` | Núcleo metodológico: `FeatureSpec`, `causal_expr` (única función que escribe un `shift`/`rolling`), `assert_series_ordered`, `assert_horizon_safe`, `CausalityError` |
| `registry.py` | Única fuente de verdad de las columnas derivadas: genera `SALES_SPECS` (29), `CALENDAR_SPECS` (12), `FLAG_SPECS` (3) y `macro_derived_specs()` (46) desde las constantes de `config.py`. `features_final_schema()` y `docs/feature_catalog.md` se derivan de aquí |
| `calendar.py` | Expresiones de las 12 columnas de calendario (`day_of_month`, codificación cíclica `sin`/`cos`, `days_to_next_event`, etc.) |
| `flags.py` | Expresiones de las 3 banderas de régimen: `has_full_history`, `is_active`, `sell_price_available` (ver D-13) |
| `scaling.py` | `fit_macro_scaler` / `apply_macro_scaler` — z-score ajustado solo sobre train (1.433 filas diarias, no 43,7 M), persistido en `macro_scaler.json` |
| `macro_selection.py` | MI + CCF sin fuga sobre 16 series agregadas (nacional/estado/categoría/estado×categoría), moving block bootstrap + test de permutación, `config_c_columns`/`config_c_deficit` (ver H-07/H-08) |
| `build_features.py` | El constructor: procesa tienda por tienda, escribe `features_final/` particionado, `verify_integrity` con los tres mecanismos V1/V2/V3 |
| `catalog.py` | Genera `docs/feature_catalog.md` desde el registro, con % de nulos medido sobre el artefacto real |

```bash
python -m src.features.macro_selection [--check-only] [--force]
python -m src.features.scaling [--check-only] [--force]
python -m src.features.build_features [--dev] [--check-only] [--force]
python -m src.features.catalog
```

---

## 9. Esquema del Feature Store base (42 columnas, tras el fix de Census)

### Identificadores y calendario (19)

`item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `d`, `date`, `sales`,
`wm_yr_wk`, `sell_price`, `wday`, `month`, `year`, `event_name_1`,
`event_type_1`, `event_name_2`, `event_type_2`, `snap`, `macro_source_month`

### Covariables macro (23)

20 columnas `fred_*` + 3 columnas `census_*` (`census_marts_4451`,
`census_marts_452`, `census_marts_722` — tras el fix de S2, tabla original
tenía solo 1 columna Census, ver H-05).

### Nulos esperados

| Columna | % nulos | Motivo |
|---------|---------|--------|
| `event_name_2` / `event_type_2` | 99,79% | Pocos días tienen un segundo evento |
| `event_name_1` / `event_type_1` | 91,86% | La mayoría de días no tiene evento |
| `sell_price` | 20,78% | El ítem aún no se vendía en esa tienda |

**Ninguna otra columna admite nulos.** `sales` nunca es nulo: un día sin venta
es un `0` explícito, porque el denominador del RMSSE depende de ello.

### Cobertura por split

| Split | Rango | Días | Filas | % |
|-------|-------|------|-------|---|
| Entrenamiento | 2011-01-29 → 2014-12-31 | 1.433 | 43.692.170 | 73,8% |
| Validación (HPO) | 2015-01-01 → 2015-12-31 | 365 | 11.128.850 | 18,8% |
| Test | 2016-01-01 → 2016-05-22 | **143** | 4.360.070 | 7,4% |

---

## 10. Esquema de `features_final` (132 columnas, Sprint S2)

Extiende la capa base (42 columnas) con cuatro familias de features derivadas
(90 columnas), generadas desde `src/features/registry.py` y documentadas
columna por columna en `docs/feature_catalog.md`.

| Familia | Nº | Nombres | Tipo | Familia h |
|---|---:|---|---|---|
| Base (capa `feature_store/`) | 42 | sin cambios (20 `fred_*` + 3 `census_*` tras H-05) | — | — |
| Lags sales | 5 | `sales_lag_{1,7,14,28,365}` | Int16 | H1 (1, 7, 14) / H28 (28, 365) |
| Rolling H1 | 12 | `sales_roll_{mean,std,q25,q75}_{7,14,28}` | Float32 | H1 (offset=1) |
| Rolling H28 | 12 | idem + sufijo `_h28` | Float32 | H28 (offset=28) |
| Calendario | 12 | `day_of_month`, `week_of_year`, `day_of_year`, `is_weekend`, `is_event`, `n_events`, `days_to_next_event`, `days_since_last_event`, `{wday,woy}_{sin,cos}` | Int8/Int16/Float32 | known future |
| Banderas de régimen | 3 | `has_full_history`, `is_active`, `sell_price_available` | Int8 | mask (ver D-13) |
| Macro z-score | 23 | `{fred_*,census_*}_z` | Float32 | known |
| Macro YoY | 23 | `{fred_*,census_*}_yoy` | Float32 | known |

**Total: 42 + 29 (sales) + 12 (calendario) + 3 (banderas) + 46 (macro
derivada) = 132 columnas.**

Las dos familias H1/H28 de `sales_lag_*`/`sales_roll_*` separan **causalidad**
(`f(t)` no contiene `y(t)`, propiedad de la tabla) de **disponibilidad a
horizonte h** (propiedad del esquema de pronóstico) — ver D-12.
`assert_horizon_safe(specs, horizon=M5_FORECAST_HORIZON)` lanza si se usa una
feature H1 donde se exige seguridad a h=28.

**Verificado sobre el artefacto real:** 59.181.090 filas × 132 columnas, 60
archivos Parquet, ~2,0 GB en disco, particionado `year=YYYY/store_id=XX/`
(mismo esquema que `feature_store/` — ver D-11). `sell_price` sigue en
20,78% de nulos (no imputado); `is_active` (bandera) resuelve su uso en
entrenamiento sin sesgar el pronóstico (D-13). `sales_lag_365` deja 18,80% de
nulos por serie, conservados; todos los modelos entrenan desde
`MODEL_TRAIN_START = "2012-01-29"` (`d_366`, ventana canónica — D-14).

`verify_integrity` corre tres mecanismos independientes sobre el Parquet
escrito:

- **V1** — invariante exacto de nulos: `null_count(f) == 30.490 × f.warmup`.
- **V2** — recomputación independiente: 200 pares (serie, t) recalculados con
  numpy desde `feature_store/` (otro artefacto, producido por S1).
- **V3** — cota de causalidad sobre disco: `sales_lag_k(t) == sales(t−k)`
  re-desplazando la propia columna `sales` del artefacto, y
  `macro_source_month < date.month_start()` revalidado tras el join.

```bash
python -m src.features.build_features --check-only
```

---

## 11. Hallazgos de los datos

Del EDA inicial (S0) y del reporte de calidad (S1):

- **Escala:** 30.490 series × 1.941 días = 59,2 M observaciones
- **Intermitencia:** el **78,2%** de las series tiene >50% de días en cero
  (el EDA de S0 reportó 78,4% sobre 1.913 días — la diferencia es la ventana)
- **Distribución:** mediana 0 unidades/SKU-día, media 1,13, máximo 763
- **Estacionalidad:** componente anual clara (STL confirma ciclo de 365 días)
- **SNAP:** efecto positivo significativo (+8,5% CA, +9,8% TX, +10,1% WI)
- **Eventos:** impacto de −5,3% en ventas promedio (no significativo globalmente)
- **Precios:** mayor coeficiente de variación en la categoría FOODS

---

## 12. Suite de tests

**336 tests · 83,33% de cobertura** (sin módulos excluidos del cómputo — ver D-08).

| Archivo | Qué cubre |
|---------|-----------|
| `test_config.py` | Invariantes de configuración, cobertura temporal, alineación, constantes de features (S2) |
| `test_schemas.py` | Los contratos **rechazan** corrupción real, no solo aceptan datos válidos |
| `test_align.py` | **R07** macro: día 1 de mes, frontera entre meses, 29 de febrero, rezago 0 |
| `test_download_m5.py` | Integridad en dos niveles, checksums, credenciales, descarga simulada |
| `test_etl_fred.py` | Caché incompleto, reporte, capa diaria, look-ahead |
| `test_etl_census.py` | API mockeada, categorías `4451`/`452`/`722`, procedencia `census_api`, test de colinealidad `44000 ≡ RSXFS` (S2, ver H-05) |
| `test_etl_m5.py` | Unpivot, joins, particionado, idempotencia |
| `test_build_feature_store.py` | Join macro, resolución de `snap`, conteo de filas |
| `test_quality_report.py` | Corrección de lo que el reporte afirma |
| `test_temporal_features.py` | **R07 endógeno** (S2): forma cerrada de lags/rolling, prueba causal por intervención, frontera entre series, input desordenado rechazado |
| `test_registry.py` | El registro genera exactamente las 90 columnas derivadas declaradas, sin duplicados |
| `test_build_features.py` | Particionado no trunca `lag_365`, invariante de nulos (V1), fuga inyectada detectada (V3), idempotencia |
| `test_catalog.py` | Snapshot: el catálogo regenerado coincide con el commiteado |
| `test_macro_selection.py` | Guard anti-fuga, prewhitening CCF, bootstrap por bloques, test de permutación, `config_c_deficit` |

**Filosofía:** los tests construyen M5 sintéticos en miniatura — con los 1.941
días reales pero pocas series — y corrompen artefactos a propósito para
comprobar que las verificaciones detectan el fallo. Una verificación que solo
se ejecuta sobre datos correctos no demuestra nada. `scaling.py` se cubre
dentro de `test_macro_selection.py`; `calendar.py` y `flags.py` (100% de
cobertura) se cubren indirectamente a través de las columnas que producen en
`test_build_features.py` — ninguno de los tres tiene un archivo `test_*`
dedicado propio.

```bash
make test                          # todos con cobertura
pytest tests/test_align.py -v      # solo R07
pytest tests/ -k "look_ahead" -v   # todos los tests anti look-ahead
pytest tests/ --no-cov -q          # rápido, sin umbral
```

---

## 13. Comandos del Makefile

### Entorno y calidad

`setup` · `update-env` · `install-hooks` · `check-env` · `test` · `test-cov` ·
`lint` · `format` · `clean` · `mlflow-ui`

### Datos crudos

`data` · `data-m5` · `data-fred` · `data-check`

### ETL (S1)

`etl-m5` · `etl-m5-dev` · `etl-fred-daily` · `etl-census` · `feature-store` ·
`feature-store-dev` · `quality-report` · `etl-all` · `etl-check` (ahora
también verifica `features_final` — ver más abajo)

### Feature engineering (S2)

`macro-selection` · `macro-scaler` · `features` · `features-dev` ·
`features-check` · `feature-catalog` · `features-all` (encadena las cinco
anteriores)

---

## 14. Guía de inicio rápido

### Retomar en una máquina ya configurada

```bash
conda activate hierarchical-forecasting
git log --oneline -5
make test          # 336 tests, 83,33% cobertura
make etl-check     # verifica las capas de S1 + features_final (S2)
```

### Reconstruir todo desde los datos crudos (~40 s la parte S1)

```bash
make etl-all
```

### Iterar rápido sobre el subset `FOODS_3` (S2–S4)

```bash
make etl-m5-dev && make feature-store-dev   # 15,9 M filas, FOODS_3 (capa base)
make features-dev                            # capa gold dev — features_final_dev/
```

```python
from src.data.build_feature_store import load_feature_store
from src.config import FEATURE_STORE_DEV_DIR

train = load_feature_store(years=[2011, 2012, 2013, 2014], base_dir=FEATURE_STORE_DEV_DIR)
```

```python
from src.features.build_features import load_features_final
from src.config import FEATURES_FINAL_DEV_DIR

train = load_features_final(base_dir=FEATURES_FINAL_DEV_DIR, stores=["CA_1"])
```

### Reconstruir la capa gold completa (S2)

```bash
make macro-selection && make macro-scaler    # selección y escalado, solo train
make features && make features-check         # features_final/ + verificación V1/V2/V3
make feature-catalog                          # docs/feature_catalog.md
# o, en un solo paso:
make features-all
```

---

## 15. Qué viene en S3 — Modelos Baseline

Sobre `features_final/` (ya construida y verificada en S2), S3 entrena los
modelos baseline (ARIMA/SARIMA, LightGBM) en configuración con y sin
covariables macro, para establecer el punto de comparación de H₁ antes de pasar
a los modelos de Deep Learning en S4.

**Decisiones que S3 hereda de S2 y debe respetar:**

- Ventana canónica única `d ≥ 366` (`MODEL_TRAIN_START`) para todos los
  modelos de la comparativa — ver D-14.
- Filtrar por `is_active == 1`; la bandera nunca es input del modelo — ver D-13.
- Familias H1/H28 de `sales_lag_*`/`sales_roll_*`: un modelo directo a h=28
  solo puede usar la familia H28 (`assert_horizon_safe`) — ver D-12.
- `config_c_columns` de `results/macro_feature_selection.json` es la Config. C
  ya seleccionada; S3/S4 la leen, **nunca re-derivan la selección**. Su tamaño
  real es 2, no 10 — ver H-08, pendiente de validación del director.

**Antes de empezar (pendientes que si bloquean S3, a diferencia de S2):**
resolver H-01 (definir el test set: 143 días vs. recuperar los 28 días de
`M5-methods`) y cerrar la revisión cruzada de R07 con el director (D-02, D-12).
Ver `docs/INFORME_AVANCE_DIRECTOR.md` para las decisiones que requieren su
validación antes de que el diseño experimental quede congelado.

---

## 16. Glosario

| Término | Definición en este proyecto |
|---------|------------------------------|
| **WRMSSE** | Métrica oficial del M5, ponderada por volumen de ventas. Objetivo de H₁ |
| **RMSSE** | Versión sin ponderar; el denominador escala por el MAE del training set |
| **Look-ahead bias** | Información del futuro filtrada al modelo. Mitigado en `align.py` (macro, D-02) y en `temporal.py` (endógeno, D-12) |
| **Capa base / silver** | `feature_store/` — datos unidos y validados, sin features derivados (42 columnas tras H-05) |
| **Capa gold** | `features_final/` — S2: lags, rolling, calendario, banderas, macro derivada (132 columnas) — ver D-11 |
| **Procedencia (`source_month`)** | Mes del que proviene cada dato macro. Hace auditable la ausencia de fuga |
| **Contrato de datos** | Esquema pandera que un artefacto debe cumplir para escribirse |
| **`expect_full`** | Si se exige el conteo exacto del M5 (30.490 × 1.941). Ver D-10 |
| **Subset dev** | `FOODS_3` — 15,9 M filas para iterar rápido. Contingencia R06. Confirmado en disco en S2 (ver H-06) para las tres capas (`m5_long_dev`, `feature_store_dev`, `features_final_dev`) |
| **Idempotente** | Reejecutar no reconstruye si el artefacto existe y es íntegro |
| **SNAP** | Programa de asistencia alimentaria de EE.UU.; correlaciona con picos en FOODS |
| **MinT** | Minimum Trace, reconciliación jerárquica óptima (Wickramasuriya et al., 2019) |
| **Gate bloqueante** | Condición que debe cumplirse para avanzar de sprint |
| **Familia H1 / H28** | Etiqueta de un `FeatureSpec` de `sales`: H1 (offset=1, un paso) o H28 (offset=28, seguro para pronóstico directo a h=28) — ver D-12 |
| **`is_active`** | Bandera de régimen: filas posteriores a la introducción del ítem en la tienda. Solo para excluir filas de entrenamiento — ver D-13 |
| **Config. A/B/C** | Tratamientos macro del §4.4 del plan: A sin macro, B con el vector completo, C con el top-K por MI (`MACRO_TOP_K=10`, obtiene 2 — ver H-08) |
| **n efectivo (MI/CCF)** | 48 meses, no las 59,2 M filas del feature store — las macro son nacionales y mensuales. Ver H-07 |

---

## 17. Historial de commits relevantes

| Commit | Sprint | Qué aportó |
|--------|--------|------------|
| `c1d8235` | S0 | Estructura inicial, `config.py`, entorno reproducible |
| `a6af1a3` | S0 | `download_m5.py` + targets de datos |
| `9b6ab04` | S0 | `etl_fred.py` — ingesta FRED |
| `fd200fb` | S0 | Notebook de EDA inicial |
| `660b08f` | S1 | Contratos pandera + constantes de cobertura temporal |
| `941f1ba` | S1 | ETL M5 wide → long particionado |
| `fff156e`, `425eb36` | — | Fijación exacta de versiones en `environment.yml` |
| `f006037` | S1 | Alineación anti look-ahead + Census Bureau |
| `8f7eb73` | S1 | Feature Store base (join M5 + macro) |
| `4bf663a` | S1 | Reporte de calidad de datos |
| `63fef92` | S1 | Cierre de sprint y documentación de estado (**HEAD actual**) |

**Nota (2026-09-13):** todo el trabajo de S2 — fix de Census (H-05),
`src/features/` completo, `features_final/`, escalador y selección macro,
catálogo, 336 tests — está en el working tree, verificado, pero **sin
commitear**. No hay commits de S2 en este historial todavía; el cierre de
sprint (`fix(S1)` para la Fase 0 de corrección + `feat(S2)` para el resto, según
el plan de sprint) es una decisión del tesista.

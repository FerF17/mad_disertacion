# Referencia Técnica del Proyecto

**Última actualización:** 2026-08-10
**Sprint actual:** S1 — Pipeline ETL (**completado**)
**Próximo sprint:** S2 — Feature Engineering (08–28 Jul 2026)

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

### Artefactos de datos disponibles

| Ruta | Filas / tamaño | Descripción |
|------|----------------|-------------|
| `data/raw/m5/` | 476 MB, 5 CSV | M5 crudo con checksums MD5 |
| `data/raw/fred/` | 20 series | Series macro 2010-01 → 2016-12 |
| `data/raw/census/` | 1 serie | MARTS o su espejo FRED (ver `provenance.json`) |
| `data/processed/m5_long/` | 59.181.090 · 89 MB | Ventas long + calendario + precio |
| `data/processed/fred_daily.parquet` | 1.969 × 20 | Macro alineada con rezago de 1 mes |
| `data/processed/census_retail_daily.parquet` | 1.969 × 1 | Census alineado igual |
| `data/processed/feature_store/` | 59.181.090 × 40 · 312 MB | **Insumo de S2** |
| `data/processed/*_dev/` | 15.974.430 | Subset `FOODS_3` para iterar rápido |
| `results/data_quality_report.html` | 15 KB | Auditoría del feature store |

### Métricas verificadas

- Reconstrucción completa desde cero: **40,4 s** (criterio de aceptación: < 30 min)
- Look-ahead bias: **0 fugas en 59.181.090 filas**
- Suite de tests: **177 tests**, **83% de cobertura** sin exclusiones
- Conteo exacto del M5: 30.490 × 1.941 = 59.181.090 ✓

### Pendientes que bloquean sprints futuros

| Pendiente | Bloquea | Referencia |
|-----------|---------|------------|
| Decidir el test set definitivo (143 días vs. recuperar 28 días de `M5-methods`) | S3 | H-01 |
| Revisión cruzada de R07 con el director | S3 | D-02 |
| Solicitar `CENSUS_API_KEY` (opcional; hay degradación funcional) | — | H-02 |
| Confirmar el rezago macro: 1 mes (actual) o 2 meses | S2 | D-03 |

---

## 3. Arquitectura del pipeline de datos

Tres capas, con un contrato formal en cada frontera:

```
   raw (bronze)                processed (silver)              S2 (gold)
   ─────────────               ──────────────────              ─────────
   m5/*.csv          ─┐
   fred/*.csv         ├──►  m5_long/          ─┐
   census/*.csv      ─┘     fred_daily.parquet ├──►  feature_store/  ──►  lags,
                            census_daily...   ─┘                          rolling,
                                                                          calendar
```

**Regla de oro del proyecto:** ningún módulo lee variables de entorno salvo
`src/config.py`, y ningún artefacto se escribe sin validarse contra su contrato
en `src/data/schemas.py`.

### Flujo de ejecución

```bash
make data          # descarga M5 (Kaggle) + FRED    → data/raw/
make etl-m5        # wide → long particionado       → m5_long/
make etl-fred-daily# alineación anti look-ahead     → fred_daily.parquet
make etl-census    # MARTS o espejo FRED            → census_retail_daily.parquet
make feature-store # join de las tres capas         → feature_store/
make quality-report# auditoría                      → results/*.html
# make etl-all encadena las cinco últimas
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
| `DATA_QUALITY_REPORT_PATH` | `results/data_quality_report.html` |
| `PARQUET_PARTITION_KEYS` | `("year", "store_id")` |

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
| `CENSUS_MARTS_CATEGORIES` | `4400A`, `44000`, `44X72` |
| `DEV_SUBSET_DEPT` | `FOODS_3` |

### Catálogo FRED — 20 series

**Core (8):** `PCE`, `CPIAUCSL`, `UNRATE`, `UMCSENT`, `CSUSHPISA`, `TOTALSL`,
`RSXFS`, `INDPRO`.

**Extendidas (+12):** `DSPIC96`, `HOUST`, `M2SL`, `T10Y2Y`, `VIXCLS`,
`DCOILWTICO`, `USEPUINDXD`, `JTSJOL`, `ISRATIO`, `RETAILIMSA`, `PPIFIS`,
`DTWEXBGS`.

Cinco de ellas (`T10Y2Y`, `VIXCLS`, `DCOILWTICO`, `USEPUINDXD`, `DTWEXBGS`) son
de **frecuencia diaria**; `align.to_monthly()` las promedia por mes.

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

Descarga desde el origen con **degradación al espejo de FRED** (`RSXFS`) si la
API falla. La fuente efectivamente usada se registra en
`data/raw/census/provenance.json`, para que el origen del dato nunca sea
ambiguo al redactar los resultados.

```bash
python -m src.data.etl_census [--check-only] [--force]
```

Desde 2026 la API exige `CENSUS_API_KEY`; sin ella responde HTTP 200 con una
página HTML "Missing Key" (ver H-02).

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

---

## 8. Esquema del Feature Store (40 columnas)

### Identificadores y calendario (19)

`item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `d`, `date`, `sales`,
`wm_yr_wk`, `sell_price`, `wday`, `month`, `year`, `event_name_1`,
`event_type_1`, `event_name_2`, `event_type_2`, `snap`, `macro_source_month`

### Covariables macro (21)

20 columnas `fred_*` + 1 columna `census_*`.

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

## 9. Hallazgos de los datos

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

## 10. Suite de tests

**177 tests · 83% de cobertura** (sin módulos excluidos del cómputo — ver D-08).

| Archivo | Tests | Qué cubre |
|---------|-------|-----------|
| `test_config.py` | 16 | Invariantes de configuración, cobertura temporal, alineación |
| `test_schemas.py` | 18 | Los contratos **rechazan** corrupción real, no solo aceptan datos válidos |
| `test_align.py` | 20 | **R07**: día 1 de mes, frontera entre meses, 29 de febrero, rezago 0 |
| `test_download_m5.py` | 19 | Integridad en dos niveles, checksums, credenciales, descarga simulada |
| `test_etl_fred.py` | 23 | Caché incompleto, reporte, capa diaria, look-ahead |
| `test_etl_census.py` | 17 | API mockeada, "Missing Key", degradación, procedencia |
| `test_etl_m5.py` | 28 | Unpivot, joins, particionado, idempotencia |
| `test_build_feature_store.py` | 21 | Join macro, resolución de `snap`, conteo de filas |
| `test_quality_report.py` | 15 | Corrección de lo que el reporte afirma |

**Filosofía:** los tests construyen M5 sintéticos en miniatura — con los 1.941
días reales pero pocas series — y corrompen artefactos a propósito para
comprobar que las verificaciones detectan el fallo. Una verificación que solo
se ejecuta sobre datos correctos no demuestra nada.

```bash
make test                          # todos con cobertura
pytest tests/test_align.py -v      # solo R07
pytest tests/ -k "look_ahead" -v   # todos los tests anti look-ahead
pytest tests/ --no-cov -q          # rápido, sin umbral
```

---

## 11. Comandos del Makefile

### Entorno y calidad

`setup` · `update-env` · `install-hooks` · `check-env` · `test` · `test-cov` ·
`lint` · `format` · `clean` · `mlflow-ui`

### Datos crudos

`data` · `data-m5` · `data-fred` · `data-check`

### ETL (S1)

`etl-m5` · `etl-m5-dev` · `etl-fred-daily` · `etl-census` · `feature-store` ·
`feature-store-dev` · `quality-report` · `etl-all` · `etl-check`

---

## 12. Guía de inicio rápido

### Retomar en una máquina ya configurada

```bash
conda activate hierarchical-forecasting
git log --oneline -5
make test          # 177 tests
make etl-check     # verifica las cuatro capas procesadas
```

### Reconstruir todo desde los datos crudos (~40 s)

```bash
make etl-all
```

### Iterar rápido durante S2

```bash
make etl-m5-dev && make feature-store-dev   # 15,9 M filas, FOODS_3
```

```python
from src.data.build_feature_store import load_feature_store
from src.config import FEATURE_STORE_DEV_DIR

train = load_feature_store(years=[2011, 2012, 2013, 2014], base_dir=FEATURE_STORE_DEV_DIR)
```

---

## 13. Qué viene en S2 (08–28 Jul 2026)

Sobre `feature_store/`, construir las cuatro capas de features del §4.3 del plan:

1. **Lags:** `y(t-1)`, `y(t-7)`, `y(t-14)`, `y(t-28)`, `y(t-365)` por serie
2. **Rolling stats:** media, desviación y percentiles 25/75 en ventanas de 7, 14 y 28 días
3. **Calendario:** codificación de día de semana, mes, semana del año, eventos, SNAP
4. **Selección macro:** mutual information y cross-correlation (CCF) sobre las 21 covariables

Entregables: `notebooks/02_eda_macro_correlation.ipynb`,
`notebooks/03_feature_engineering.ipynb`, `src/features/build_features.py`,
`docs/feature_catalog.md`, `data/processed/features_final.parquet`.

**Antes de empezar:** resolver H-01 (test set) y confirmar D-03 (rezago macro),
porque ambos afectan a los datos sobre los que S2 calculará los features.

---

## 14. Glosario

| Término | Definición en este proyecto |
|---------|------------------------------|
| **WRMSSE** | Métrica oficial del M5, ponderada por volumen de ventas. Objetivo de H₁ |
| **RMSSE** | Versión sin ponderar; el denominador escala por el MAE del training set |
| **Look-ahead bias** | Información del futuro filtrada al modelo. Mitigado en `align.py`; ver D-02 |
| **Capa base / silver** | `feature_store/` — datos unidos y validados, sin features derivados |
| **Procedencia (`source_month`)** | Mes del que proviene cada dato macro. Hace auditable la ausencia de fuga |
| **Contrato de datos** | Esquema pandera que un artefacto debe cumplir para escribirse |
| **`expect_full`** | Si se exige el conteo exacto del M5 (30.490 × 1.941). Ver D-10 |
| **Subset dev** | `FOODS_3` — 15,9 M filas para iterar rápido. Contingencia R06 |
| **Idempotente** | Reejecutar no reconstruye si el artefacto existe y es íntegro |
| **SNAP** | Programa de asistencia alimentaria de EE.UU.; correlaciona con picos en FOODS |
| **MinT** | Minimum Trace, reconciliación jerárquica óptima (Wickramasuriya et al., 2019) |
| **Gate bloqueante** | Condición que debe cumplirse para avanzar de sprint |

---

## 15. Historial de commits relevantes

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

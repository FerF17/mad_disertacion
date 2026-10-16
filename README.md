# Hierarchical Demand Forecasting with Macroeconomic Integration

**Disertación de Maestría en Ciencia de Datos**

Marco de predicción jerárquica de demanda con integración de variables macroeconómicas
exógenas (FRED API): un framework end-to-end reproducible (datos → features → modelos → evaluación → reconciliación) sobre el M5 Walmart Dataset.

---

## Hipótesis Central

$H_1$: La incorporación de indicadores macroeconómicos FRED produce una reducción
estadísticamente significativa del WRMSSE en el modelo TFT sobre el M5 dataset,
frente al baseline sin variables exógenas ($p < 0.05$, bootstrap pareado, $B = 1.000$).

---

## Estado del Proyecto

| Sprint | Período          | Estado          | Descripción                          |
|--------|------------------|-----------------|--------------------------------------|
| S0     | 03–16 Jun 2026   | ✅ Completado   | Fundaciones y configuración de entorno |
| S1     | 17 Jun–07 Jul    | ✅ Completado   | Pipeline ETL (M5 + FRED)              |
| S2     | 08–28 Jul (real: cierre 13-sep) | ✅ Completado | Feature Engineering |
| S3     | 29 Jul–18 Ago    | ✅ Completado (run completo 2026-10-03; gate NO CUMPLE → null finding R04; cierre formal pendiente de bootstrap/D-24) | Modelos Baseline |
| S4     | 19 Ago–08 Sep    | ✅ Técnicamente cerrado (2026-10-08; gate de validación NO CUMPLE, H-22; **H₁ rechazada en test 2016**: B +24,4% peor que A, IC 95% [+0,156; +0,190], H-23; LightGBM también peor con macro en test, +4,4%/+2,5%, significativo; diagnóstico de H-22 hecho en H-24: hipótesis parcialmente apoyada en validación, no sostenida en test; notebooks 04/04b/05/06 ejecutados en el servidor el 2026-10-11 (04/05/06 autocontenidos sobre FOODS_3, D-29): el daño de la macro al TFT se reproduce en dev, val +26,6% / test +3,3%, H-26; H-25 confirmado: el run full predijo con 112 días de historia; pendiente: validación del director) | TFT (Config. A vs B)                 |
| S5     | 09–29 Sep        | ✅ Ejecutado (2026-10-12 en el servidor, commit `37c90cb`; H-27/H-28): BU gana en LightGBM A/B y TFT A (WRMSSE val 0,6539 / 0,6657 / 0,7362) y MinT-WLS en TFT B (0,8187); mismo orden en test; la brecha A/B del TFT baja de +27,5% a <1% con reconciliación, pero B reconciliado sigue peor que A-BU (+11,2% val); sensibilidad H-25 repredicha con 168 días: la brecha A/B baja de +27,5% a +11,2% en validación y de +24,4% a +6,3% en test (IC 95% [+0,036; +0,047]; WRMSSE test A 0,6567, B 0,6983; `make tft-h25-test` corrido una vez el 2026-10-14, commit `9759b0b`); B sigue peor con IC enteramente positivo, así que el rechazo de H₁ es robusto al defecto (D-31), con la magnitud corregida; `predict_windows` corregido en `src/` para runs futuros; pendiente: validación del director | Reconciliación Jerárquica            |
| S6     | 30 Sep–13 Oct    | ➖ Retirado (D-32) | ~~API REST + Framework~~             |
| S7     | 14 Oct–03 Nov    | ⬜ Pendiente    | Escritura de Disertación             |
| S8     | 04–24 Nov        | ⬜ Pendiente    | Defensa                              |

> El cronograma nominal quedó desfasado **~2 sprints** (S2 cerró el
> 13-sep-2026, no el 28-jul-2026 — ~7 semanas de retraso). Ver
> [docs/INFORME_AVANCE_DIRECTOR.md](docs/INFORME_AVANCE_DIRECTOR.md) para el
> re-baseline de S3–S8 sometido a decisión del director.
>
> **Enmienda de alcance (13-oct-2026, D-32):** se retira la API REST (S6) y, con ella, RQ2/H₂ (aceptada por el director el 13-oct-2026). "End-to-end" se lee como datos → features → modelos → evaluación → reconciliación; la reproducibilidad se documenta, no se contrasta como hipótesis.

### Lo que existe hoy

| Artefacto | Contenido |
|-----------|-----------|
| `data/processed/m5_long/` (+ `_dev`) | 59.181.090 filas — ventas SKU × día + calendario + precio. Subset dev `FOODS_3` confirmado en disco |
| `data/processed/fred_daily.parquet` | 1.969 días × 20 indicadores macro, alineados sin look-ahead |
| `data/processed/feature_store/` (+ `_dev`) | 59.181.090 filas × 39 columnas — capa base *silver* |
| `data/processed/features_final/` (+ `_dev`) | **59.181.090 filas × 123 columnas**, ~2,0 GB, 60 Parquet — capa gold de S2: lags, rolling, calendario, banderas, macro z-score/YoY |
| `results/macro_scaler.json` / `results/macro_feature_selection.json` | Escalador y selección macro (MI/CCF), ajustados solo sobre train |
| `results/baseline_results.csv` / `baseline_metrics.json` / `shap_baseline_lgbm.csv` / `wrmsse_weights.parquet` | Resultados de S3 sobre el M5 completo (6 runs, WRMSSE en validación 2015, SHAP de LightGBM Config. B) y pesos/escalas del WRMSSE |
| `docs/feature_catalog.md` | Catálogo de las 90 columnas derivadas, generado desde el registro |
| `results/data_quality_report.html` | Auditoría del feature store: gates, splits, nulos, macro |

**Métricas verificadas:** reconstrucción completa del pipeline en **40 s**
(criterio: < 30 min) · **0 fugas de look-ahead** en 59,2 M filas (macro y
endógena) · **696 tests** · **83,47% de cobertura** (2026-10-14) · `features_final/`
verificado end-to-end (V1/V2/V3 + contrato + composición) sobre 59.181.090
filas × 123 columnas.

Los hallazgos y decisiones de diseño están en [docs/DECISIONS.md](docs/DECISIONS.md).
La referencia técnica completa, en [docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md).

### Resultado de S3 (M5 completo, validación 2015, 13 orígenes)

Run ejecutado el 2026-10-03 en el servidor universitario (~22 min el pipeline
completo). WRMSSE en validación:

| Modelo | Config | Objetivo | WRMSSE |
|--------|--------|----------|-------:|
| LightGBM | A (sin macro) | tweedie | 0,653950 |
| LightGBM | B (macro completa) | tweedie | 0,664427 |
| LightGBM | C (top-K MI) | tweedie | 0,669796 |
| SeasonalNaive | — | — | 1,018983 |

**[GATE] de S3: NO CUMPLE** — WRMSSE(B) ≥ WRMSSE(A) (B +1,60% peor). Es un
*null finding* publicable contemplado por el riesgo R04, y contradice el
ensayo en dev (`FOODS_3`), que no generalizó (H-16). Con objetivo `regression`
el signo se invierte (−1,05%). El bootstrap pareado (D-25) no encuentra
ninguna mejora significativa de la macro en validación; en test 2016, con
macro LightGBM es significativamente peor en ambas variantes (H-23). Detalle, delta por nivel y SHAP en
[docs/INFORME_AVANCE_DIRECTOR.md](docs/INFORME_AVANCE_DIRECTOR.md) y en
[docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md) §11. Decisiones
pendientes del director: D-24 a D-26 en [docs/DECISIONS.md](docs/DECISIONS.md).

---

## Reproducción Rápida

```bash
# 1. Clonar el repositorio
git clone https://github.com/FerF17/mad_disertacion.git
cd mad_disertacion

# 2. Crear el entorno conda
make setup
conda activate hierarchical-forecasting

# 3. Configurar credenciales
cp .env.example .env
# Editar .env: FRED_API_KEY, KAGGLE_USERNAME/KAGGLE_KEY

# 4. Verificar instalación
make check-env
make test

# 6. Descargar los datos crudos (~476 MB, una sola vez)
make data

# 7. Construir todas las capas procesadas de S1 (~40 s)
make etl-all

# 8. Construir la capa gold de feature engineering (S2)
make macro-selection && make macro-scaler
make features && make feature-catalog

# 9. Verificar la integridad de todos los artefactos (S1 + S2)
make etl-check
make features-check
```

---

## Comandos principales

| Comando | Qué hace |
|---------|----------|
| `make data` | Descarga M5 (Kaggle) + series FRED |
| `make etl-m5` | Transforma el M5 de formato wide a long particionado |
| `make etl-fred-daily` | Alinea las 20 series FRED a frecuencia diaria (anti look-ahead) |
| `make feature-store` | Construye la capa base del Feature Store |
| `make quality-report` | Genera `results/data_quality_report.html` |
| `make etl-all` | Encadena las cuatro etapas anteriores |
| `make etl-check` | Verifica la integridad de todas las capas procesadas (S1 + `features_final`) |
| `make macro-selection` | Selecciona covariables macro (MI + CCF, solo train) |
| `make macro-scaler` | Ajusta el escalador z-score macro (solo train) |
| `make features` | Construye la capa gold `features_final/` (S2) |
| `make features-dev` | Igual, solo `FOODS_3` (subset de desarrollo) |
| `make features-check` | Verifica `features_final/` (V1/V2/V3 + contrato) |
| `make feature-catalog` | Genera `docs/feature_catalog.md` desde el registro |
| `make features-all` | Encadena las cinco etapas de feature engineering |
| `make baselines` | Orquesta los 6 runs de S3 (`SeasonalNaive` + LightGBM) y evalúa el [GATE] |
| `make baselines-dev` | Igual, solo `FOODS_3` (subset de desarrollo) |
| `make baselines-check` | Verifica los resultados de los 6 runs |
| `make shap-analysis` | Importancia SHAP de LightGBM Config. B (RQ3) |
| `make baselines-all` | Encadena `wrmsse-weights`, `baselines` y `shap-analysis` |
| `make server-run STAGE=...` | Ejecuta el pipeline por etapas (solo en el servidor; ver `docs/SERVIDOR.md`) |
| `make test` | Suite pytest con cobertura (umbral: 80%, real: 81,38%) |
| `make lint` | Ejecuta flake8 sobre `src/` y `tests/` (`make format` aplica black + isort) |

Todos los comandos de ETL aceptan `--dev` para operar sobre el subset
`FOODS_3`, que reduce el dataset a 15,9 M filas para iterar en segundos.

---

## Ejecución en Servidores Universitarios

El desarrollo local (`--dev`, subset `FOODS_3`) alcanza para iterar, pero el
pipeline completo (M5 entero + baselines LightGBM, y a futuro TFT) requiere
más RAM/cómputo del que tiene una máquina de desarrollo típica. Para esos
runs completos se usa un servidor de la universidad: ver la guía paso a paso
en [docs/SERVIDOR.md](docs/SERVIDOR.md) (`make server-setup`, `make server-run
STAGE=...`, `make server-pack`, `make import-results TARBALL=...`).

### Reconciliación jerárquica (S5)

Diseño preregistrado en D-30 ([docs/DECISIONS.md](docs/DECISIONS.md)):

- **Hoja (L12):** los pronósticos oficiales de S3/S4 (TFT A/B y LightGBM A/B
  tweedie).
- **Nodos agregados (L1–L11):** AutoETS por nodo y origen, sin macro.
- **Estrategias comparadas:** Base, Bottom-up, Top-down y MinT-OLS/WLS
  (`hierarchicalforecast`).
- **Protocolo:** la estrategia se elige en validación 2015 y el test 2016 se
  evalúa una sola vez, con centinela.

**Resultados (2026-10-12, [H-27](docs/DECISIONS.md) y [H-28](docs/DECISIONS.md)):**
la reconciliación con bases AutoETS no mejora a los modelos de ML (la suma
bottom-up ya es mejor en los agregados): BU gana en LightGBM A/B y TFT A y
MinT-WLS en TFT B, en validación y en test. Reconciliando, la brecha A/B del
TFT baja de +27,5% a menos del 1%, pero porque se sustituyen los agregados de
ambos brazos; el veredicto de H₁ no cambia. La sensibilidad H-25
(repredecir con 168 días) reduce la brecha del TFT de +27,5% a +11,2% en
validación y de +24,4% a +6,3% en test (IC 95% [+0,036; +0,047]): el rechazo de
H₁ es robusto al defecto y la magnitud se reporta corregida (D-31). Los tests
de S5 ya están consumidos; no repetir `make reconcile-test` ni
`make tft-h25-test`.

El cómputo pesado corre en el servidor:

```bash
make reconcile          # validación (AutoETS + reconciliación)
make reconcile-test     # test único de S5 (centinela results/reconciliation_test.csv)
make tft-h25            # sensibilidad H-25: re-predicción del TFT con input_size=168 (1 GPU)
# make tft-h25-test     # ya ejecutado una vez (2026-10-14, centinela results/h25_sensitivity_test.csv): no repetir
```

En local solo hay humo: `make reconcile-dev`. Guía completa en
[docs/SERVIDOR.md](docs/SERVIDOR.md).

### Notebooks de documentación

`01_etl_pipeline.ipynb` es el prototipo del ETL de S1 que luego se estandarizó en
`src/data/`: replica celda a celda la verificación de los crudos, los contratos,
`m5_long`, `fred_daily` (rezago de 1 mes, sin look-ahead) y el `feature_store` sobre
el M5 completo, escribe en `results/notebooks_dev/01/` y comprueba que sus
artefactos son idénticos a los de `make etl-all`.

Los notebooks `04`, `05` y `06` son **autocontenidos sobre el subset dev
`FOODS_3`** (8.230 series): cada celda escribe paso a paso lo que hacen los
`.py` de `src/` con el M5 completo (ETL desde `data/raw/`, rezago macro,
features, LightGBM/SeasonalNaive, TFT A/B, WRMSSE, gate, bootstrap y test),
sin importar los módulos de `src/` (salvo una celda opcional
`NB_CROSSCHECK=1` que contrasta cifras). Solo necesitan los CSV crudos del M5
y de FRED, escriben en `results/notebooks_dev/` y se ejecutan en orden
04 → 05 → 06/07 (`07` = reconciliación de S5 sobre `FOODS_3`). `04b` lee los artefactos del run full y sirve de contraste.
Se ejecutan en el servidor con `jupyter nbconvert --to notebook --execute
--inplace` y se commitean con sus salidas (ver
[docs/SERVIDOR.md](docs/SERVIDOR.md), D-29 en
[docs/DECISIONS.md](docs/DECISIONS.md)). El diagnóstico full de H-24 se
regenera con `python -m src.evaluation.macro_shift [--force]` (~3 min, solo
lectura).

---

## Estructura del Repositorio

```
hierarchical-demand-forecasting/
├── src/                        # Código fuente Python (paquete principal)
│   ├── config.py               # Configuración centralizada — única fuente de constantes
│   ├── data/                   # ETL: M5 + FRED + Feature Store  ✅ S1
│   │   ├── schemas.py          #   Contratos de datos formales (pandera)
│   │   ├── align.py            #   Regla anti look-ahead (única implementación)
│   │   ├── download_m5.py      #   Descarga e integridad del M5 (Kaggle)
│   │   ├── etl_m5.py           #   Wide → long particionado
│   │   ├── etl_fred.py         #   Series FRED + capa diaria alineada
│   │   ├── build_feature_store.py  # Join de las dos capas
│   │   └── quality_report.py   #   Reporte de calidad en HTML
│   ├── features/                ✅ S2 — Feature engineering (features_final)
│   │   ├── temporal.py         #   Regla causal: FeatureSpec, causal_expr, assert_horizon_safe
│   │   ├── registry.py         #   Única fuente de verdad de las 90 columnas derivadas
│   │   ├── calendar.py         #   12 columnas de calendario (known future covariates)
│   │   ├── flags.py            #   3 banderas de régimen (has_full_history, is_active, ...)
│   │   ├── scaling.py          #   Escalador z-score macro, solo train
│   │   ├── macro_selection.py  #   Selección MI + CCF sin fuga (Config. C)
│   │   ├── build_features.py   #   El constructor: escribe features_final/, verify_integrity
│   │   └── catalog.py          #   Genera docs/feature_catalog.md desde el registro
│   ├── models/                 # SeasonalNaive, LightGBM (S3); TFT Config A vs B (S4, cerrado técnicamente: H₁ rechazada, H-23)
│   ├── evaluation/             # WRMSSE, RMSSE, bootstrap paired test, diagnóstico macro_shift (H-24)
│   └── reconciliation/         # S5 (D-30): bases AutoETS L1–L11 (base_ets.py) y Base/BU/TD/MinT-OLS/WLS (hierarchical_reconciliation.py)
├── notebooks/                  # Análisis exploratorios y experimentos
│   ├── 00_eda_initial.ipynb            # S0 — EDA inicial
│   ├── 01_etl_pipeline.ipynb           # S1 — prototipo del ETL (src/data): crudos → m5_long, fred_daily, feature_store
│   ├── 02_eda_macro_correlation.ipynb  # S2 — MI/CCF, prewhitening, MSTL agregado
│   ├── 03_feature_engineering.ipynb    # S2 — regla causal, warm-up, z-score train-only
│   ├── 04_baseline_experiments.ipynb   # S3 — autocontenido (FOODS_3): dato crudo → baselines, gate, test
│   ├── 04b_baseline_full_results.ipynb # S3 — run completo + test, contraste dev vs. full
│   ├── 05_dl_experiments.ipynb         # S4 — autocontenido (FOODS_3): TFT A vs B, HPO, gate, H₁
│   ├── 06_macro_shift_diagnostic.ipynb # S4 — autocontenido (FOODS_3): desplazamiento macro (H-24)
│   └── 07_reconciliation.ipynb         # S5 — autocontenido (FOODS_3): reconciliación jerárquica (D-30)
├── tests/                      # Suite pytest — 696 tests, 83,47% cobertura
├── data/                       # Datasets (no versionados — ver .gitignore)
│   ├── raw/                    #   M5 CSV, FRED CSV
│   └── processed/              #   m5_long, fred_daily, feature_store,
│                                #   features_final (+ variantes _dev de cada capa)
├── scripts/server/             # Scripts del servidor (run_pipeline.sh, pack_results.sh, ...)
├── models/                     # Checkpoints de modelos entrenados
├── results/                    # Métricas, reportes y resultados
│   ├── macro_scaler.json               # Escalador z-score macro (commiteado)
│   ├── macro_feature_selection.json    # Selección MI/CCF + Config. C (commiteado)
│   ├── macro_selection_matrix.csv      # Matriz completa 20 × 16 × 3
│   ├── wrmsse_weights.parquet          # Escalas + pesos del WRMSSE (S3, commiteado)
│   ├── baseline_results.csv            # S3: WRMSSE de los 6 runs, M5 completo
│   ├── baseline_metrics.json           # S3: métricas y [GATE]
│   ├── shap_baseline_lgbm.csv          # S3: SHAP de LightGBM Config. B
│   └── macro_shift_*.{csv,json}        # S4: diagnóstico del desplazamiento macro (H-24, commiteado)
├── figures/                    # Figuras para la disertación (300 DPI)
├── docs/
│   ├── PROJECT_REFERENCE.md    # Referencia técnica completa
│   ├── DECISIONS.md            # Decisiones de diseño y hallazgos
│   ├── SERVIDOR.md             # Guía de ejecución en el servidor universitario
│   ├── feature_catalog.md      # Catálogo de features, generado (S2)
│   └── INFORME_AVANCE_DIRECTOR.md  # Informe de avance para el director
├── environment.yml             # Entorno conda reproducible (versiones fijas)
├── Makefile                    # Comandos de automatización
└── setup.md                    # Guía de reproducción completa
```

---

## Referencias Clave

- Lim, B. et al. (2021). Temporal Fusion Transformers. *Int. J. Forecasting*, 37(4).
- Makridakis, S. et al. (2022). M5 Accuracy Competition. *Int. J. Forecasting*, 38(4).
- McCracken, M. & Ng, S. (2020). FRED-MD. *J. Business & Economic Statistics*, 38(4).
- Wickramasuriya, S. et al. (2019). Optimal MinT reconciliation. *JASA*, 114(526).

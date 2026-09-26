# Hierarchical Demand Forecasting with Macroeconomic Integration

**Disertación de Maestría en Ciencia de Datos**

Marco de predicción jerárquica de demanda con integración de variables macroeconómicas
exógenas (FRED API): un framework end-to-end reproducible sobre el M5 Walmart Dataset.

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
| S2     | 08–28 Jul (real: cierre 13-sep) | ✅ Completado (func.) | Feature Engineering |
| S3     | 29 Jul–18 Ago    | ⬜ Siguiente    | Modelos Baseline                     |
| S4     | 19 Ago–08 Sep    | ⬜ Pendiente    | TFT (Config. A vs B)                 |
| S5     | 09–29 Sep        | ⬜ Pendiente    | Reconciliación Jerárquica            |
| S6     | 30 Sep–13 Oct    | ⬜ Pendiente    | API REST + Framework                 |
| S7     | 14 Oct–03 Nov    | ⬜ Pendiente    | Escritura de Disertación             |
| S8     | 04–24 Nov        | ⬜ Pendiente    | Defensa                              |

> El cronograma nominal quedó desfasado **~2 sprints** (S2 cerró el
> 13-sep-2026, no el 28-jul-2026 — ~7 semanas de retraso). Ver
> [docs/INFORME_AVANCE_DIRECTOR.md](docs/INFORME_AVANCE_DIRECTOR.md) para el
> re-baseline de S3–S8 sometido a decisión del director.

### Lo que existe hoy

| Artefacto | Contenido |
|-----------|-----------|
| `data/processed/m5_long/` (+ `_dev`) | 59.181.090 filas — ventas SKU × día + calendario + precio. Subset dev `FOODS_3` confirmado en disco |
| `data/processed/fred_daily.parquet` | 1.969 días × 20 indicadores macro, alineados sin look-ahead |
| `data/processed/feature_store/` (+ `_dev`) | 59.181.090 filas × 42 columnas — capa base *silver* |
| `data/processed/features_final/` (+ `_dev`) | **59.181.090 filas × 132 columnas**, ~2,0 GB, 60 Parquet — capa gold de S2: lags, rolling, calendario, banderas, macro z-score/YoY |
| `results/macro_scaler.json` / `results/macro_feature_selection.json` | Escalador y selección macro (MI/CCF), ajustados solo sobre train |
| `docs/feature_catalog.md` | Catálogo de las 90 columnas derivadas, generado desde el registro |
| `results/data_quality_report.html` | Auditoría del feature store: gates, splits, nulos, macro |

**Métricas verificadas:** reconstrucción completa del pipeline en **40 s**
(criterio: < 30 min) · **0 fugas de look-ahead** en 59,2 M filas (macro y
endógena) · **336 tests** · **83,33% de cobertura** · `features_final/`
verificado end-to-end (V1/V2/V3 + contrato + composición) sobre 59.181.090
filas × 132 columnas.

Los hallazgos y decisiones de diseño están en [docs/DECISIONS.md](docs/DECISIONS.md).
La referencia técnica completa, en [docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md).

> **Decisión pendiente antes de S3:** el test set efectivo tiene 143 días
> (2016-01-01 → 2016-05-22) y no los 171 nominales, porque los archivos
> públicos de Kaggle terminan en `d_1941`. Ver hallazgo **H-01** (no bloqueaba
> S2, sí bloquea S3).
>
> **Otras decisiones metodológicas de S2 pendientes de validación del
> director antes de S3:** ventana canónica de entrenamiento `d ≥ 366`,
> bandera `is_active`, y el hallazgo de que la Config. C
> (top-K por MI) solo obtiene 2 covariables de las 10 nominales — ver
> [docs/INFORME_AVANCE_DIRECTOR.md](docs/INFORME_AVANCE_DIRECTOR.md).

---

## Reproducción Rápida

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd hierarchical-demand-forecasting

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
| `make test` | Suite pytest con cobertura (umbral: 80%, real: 83,33%) |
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
│   ├── models/                 # SeasonalNaive, LightGBM (S3); TFT Config A vs B (S4, pendiente)
│   ├── evaluation/             # WRMSSE, RMSSE, bootstrap paired test
│   ├── reconciliation/         # MinT-OLS/WLS, Bottom-up, Top-down
│   └── api/                    # FastAPI REST service (Sprint S6)
├── notebooks/                  # Análisis exploratorios y experimentos
│   ├── 00_eda_initial.ipynb            # S0 — EDA inicial
│   ├── 02_eda_macro_correlation.ipynb  # S2 — MI/CCF, prewhitening, MSTL agregado
│   └── 03_feature_engineering.ipynb    # S2 — regla causal, warm-up, z-score train-only
├── tests/                      # Suite pytest — 336 tests, 83,33% cobertura
├── data/                       # Datasets (no versionados — ver .gitignore)
│   ├── raw/                    #   M5 CSV, FRED CSV
│   └── processed/              #   m5_long, fred_daily, feature_store,
│                                #   features_final (+ variantes _dev de cada capa)
├── models/                     # Checkpoints de modelos entrenados
├── results/                    # Métricas, reportes y resultados
│   ├── macro_scaler.json               # Escalador z-score macro (commiteado)
│   ├── macro_feature_selection.json    # Selección MI/CCF + Config. C (commiteado)
│   └── macro_selection_matrix.csv      # Matriz completa 23 × 16 × 3
├── figures/                    # Figuras para la disertación (300 DPI)
├── docs/
│   ├── PROJECT_REFERENCE.md    # Referencia técnica completa
│   ├── DECISIONS.md            # Decisiones de diseño y hallazgos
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

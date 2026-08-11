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
| S1     | 17 Jun–07 Jul    | ✅ Completado   | Pipeline ETL (M5 + FRED + Census)    |
| S2     | 08–28 Jul        | ⬜ Siguiente    | Feature Engineering                  |
| S3     | 29 Jul–18 Ago    | ⬜ Pendiente    | Modelos Baseline                     |
| S4     | 19 Ago–08 Sep    | ⬜ Pendiente    | TFT, DeepAR, N-HiTS                  |
| S5     | 09–29 Sep        | ⬜ Pendiente    | Reconciliación Jerárquica            |
| S6     | 30 Sep–13 Oct    | ⬜ Pendiente    | API REST + Framework                 |
| S7     | 14 Oct–03 Nov    | ⬜ Pendiente    | Escritura de Disertación             |
| S8     | 04–24 Nov        | ⬜ Pendiente    | Defensa                              |

### Lo que existe hoy

| Artefacto | Contenido |
|-----------|-----------|
| `data/processed/m5_long/` | 59.181.090 filas — ventas SKU × día + calendario + precio |
| `data/processed/fred_daily.parquet` | 1.969 días × 20 indicadores macro, alineados sin look-ahead |
| `data/processed/census_retail_daily.parquet` | Ventas minoristas del Census Bureau (o su espejo FRED) |
| `data/processed/feature_store/` | **59.181.090 filas × 40 columnas** — el insumo de S2 |
| `results/data_quality_report.html` | Auditoría del feature store: gates, splits, nulos, macro |

**Métricas verificadas:** reconstrucción completa del pipeline en **40 s**
(criterio: < 30 min) · **0 fugas de look-ahead** en 59,2 M filas · **177 tests**
· **83% de cobertura**.

Los hallazgos y decisiones de diseño están en [docs/DECISIONS.md](docs/DECISIONS.md).
La referencia técnica completa, en [docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md).

> **Decisión pendiente antes de S3:** el test set efectivo tiene 143 días
> (2016-01-01 → 2016-05-22) y no los 171 nominales, porque los archivos
> públicos de Kaggle terminan en `d_1941`. Ver hallazgo **H-01**.

---

## Reproducción Rápida

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd hierarchical-demand-forecasting

# 2. Crear el entorno conda
make setup
conda activate hierarchical-forecasting

# 3. Instalar pre-commit hooks
make install-hooks

# 4. Configurar credenciales
cp .env.example .env
# Editar .env: FRED_API_KEY, KAGGLE_USERNAME/KAGGLE_KEY, CENSUS_API_KEY

# 5. Verificar instalación
make check-env
make test

# 6. Descargar los datos crudos (~476 MB, una sola vez)
make data

# 7. Construir todas las capas procesadas (~40 s)
make etl-all

# 8. Verificar la integridad de los artefactos
make etl-check
```

---

## Comandos principales

| Comando | Qué hace |
|---------|----------|
| `make data` | Descarga M5 (Kaggle) + series FRED |
| `make etl-m5` | Transforma el M5 de formato wide a long particionado |
| `make etl-fred-daily` | Alinea las 20 series FRED a frecuencia diaria (anti look-ahead) |
| `make etl-census` | Ingesta del US Census Bureau (MARTS) |
| `make feature-store` | Construye la capa base del Feature Store |
| `make quality-report` | Genera `results/data_quality_report.html` |
| `make etl-all` | Encadena las cinco etapas anteriores |
| `make etl-check` | Verifica la integridad de todas las capas procesadas |
| `make test` | Suite pytest con cobertura (umbral: 80%) |
| `make lint` | Ejecuta todos los pre-commit hooks |

Todos los comandos de ETL aceptan `--dev` para operar sobre el subset
`FOODS_3`, que reduce el dataset a 15,9 M filas para iterar en segundos.

---

## Estructura del Repositorio

```
hierarchical-demand-forecasting/
├── src/                        # Código fuente Python (paquete principal)
│   ├── config.py               # Configuración centralizada — única fuente de constantes
│   ├── data/                   # ETL: M5 + FRED + Census + Feature Store  ✅ S1
│   │   ├── schemas.py          #   Contratos de datos formales (pandera)
│   │   ├── align.py            #   Regla anti look-ahead (única implementación)
│   │   ├── download_m5.py      #   Descarga e integridad del M5 (Kaggle)
│   │   ├── etl_m5.py           #   Wide → long particionado
│   │   ├── etl_fred.py         #   Series FRED + capa diaria alineada
│   │   ├── etl_census.py       #   US Census MARTS con degradación a FRED
│   │   ├── build_feature_store.py  # Join de las tres capas
│   │   └── quality_report.py   #   Reporte de calidad en HTML
│   ├── features/               # Feature engineering (Sprint S2)
│   ├── models/                 # ARIMA, ETS, LightGBM, TFT, DeepAR, N-HiTS
│   ├── evaluation/             # WRMSSE, RMSSE, bootstrap paired test
│   ├── reconciliation/         # MinT-OLS/WLS, Bottom-up, Top-down
│   └── api/                    # FastAPI REST service (Sprint S6)
├── notebooks/                  # Análisis exploratorios y experimentos
├── tests/                      # Suite pytest — 177 tests, 83% cobertura
├── data/                       # Datasets (no versionados — ver .gitignore)
│   ├── raw/                    #   M5 CSV, FRED CSV, Census CSV
│   └── processed/              #   m5_long, fred_daily, census_daily, feature_store
├── models/                     # Checkpoints de modelos entrenados
├── results/                    # Métricas, reportes y resultados
├── figures/                    # Figuras para la disertación (300 DPI)
├── docs/
│   ├── PROJECT_REFERENCE.md    # Referencia técnica completa
│   └── DECISIONS.md            # Decisiones de diseño y hallazgos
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

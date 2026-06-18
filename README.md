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
# Editar .env con FRED_API_KEY y KAGGLE_USERNAME/KAGGLE_KEY

# 5. Verificar instalación
make check-env

# 6. Ejecutar tests
make test
```

---

## Estructura del Repositorio

```
hierarchical-demand-forecasting/
├── src/                        # Código fuente Python (paquete principal)
│   ├── config.py               # Configuración centralizada del proyecto
│   ├── data/                   # ETL: M5 + FRED + Census Bureau (Sprint S1)
│   ├── features/               # Feature engineering + Feature Store (Sprint S2)
│   ├── models/                 # Modelos: ARIMA, ETS, LightGBM, TFT, DeepAR, N-HiTS
│   ├── evaluation/             # WRMSSE, RMSSE, bootstrap paired test
│   ├── reconciliation/         # MinT-OLS/WLS, Bottom-up, Top-down
│   └── api/                    # FastAPI REST service (Sprint S6)
├── notebooks/                  # Análisis exploratorios y experimentos
├── tests/                      # Suite pytest (cobertura objetivo: > 80%)
├── data/                       # Datasets (no versionados en Git — ver .gitignore)
│   ├── raw/                    # Datos crudos: M5 CSV, FRED CSV
│   └── processed/              # Feature Store en Parquet
├── models/                     # Checkpoints de modelos entrenados (no versionados)
├── results/                    # Métricas y resultados de experimentos
├── figures/                    # Figuras para la disertación (300 DPI)
├── docs/                       # Documentación técnica y académica
├── environment.yml             # Entorno conda reproducible
├── Makefile                    # Comandos de automatización
└── setup.md                    # Guía de reproducción completa
```

---

## Estado del Proyecto

| Sprint | Período          | Estado       | Descripción                          |
|--------|-----------------|--------------|--------------------------------------|
| S0     | 03–16 Jun 2026  | 🔄 En curso  | Fundaciones y configuración de entorno |
| S1     | 17 Jun–07 Jul   | ⬜ Pendiente | Pipeline ETL (M5 + FRED + Census)    |
| S2     | 08–28 Jul       | ⬜ Pendiente | Feature Engineering                  |
| S3     | 29 Jul–18 Ago   | ⬜ Pendiente | Modelos Baseline                     |
| S4     | 19 Ago–08 Sep   | ⬜ Pendiente | TFT, DeepAR, N-HiTS                  |
| S5     | 09–29 Sep       | ⬜ Pendiente | Reconciliación Jerárquica            |
| S6     | 30 Sep–13 Oct   | ⬜ Pendiente | API REST + Framework                 |
| S7     | 14 Oct–03 Nov   | ⬜ Pendiente | Escritura de Disertación             |
| S8     | 04–24 Nov       | ⬜ Pendiente | Defensa                              |

---

## Referencias Clave

- Lim, B. et al. (2021). Temporal Fusion Transformers. *Int. J. Forecasting*, 37(4).
- Makridakis, S. et al. (2022). M5 Accuracy Competition. *Int. J. Forecasting*, 38(4).
- McCracken, M. & Ng, S. (2020). FRED-MD. *J. Business & Economic Statistics*, 38(4).
- Wickramasuriya, S. et al. (2019). Optimal MinT reconciliation. *JASA*, 114(526).

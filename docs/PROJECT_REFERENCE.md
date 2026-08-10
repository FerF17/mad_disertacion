# Referencia Técnica del Proyecto — Estado Sprint S0

**Última actualización:** 2026-06-19
**Sprint actual:** S0 — Fundaciones (completado)
**Próximo sprint:** S1 — Pipeline ETL (17 Jun – 07 Jul 2026)

---

## 1. ¿Qué es este proyecto?

Este proyecto es la disertación de Maestría en Ciencia de Datos de Fernando Escobar. Investiga
si la incorporación de indicadores macroeconómicos del Federal Reserve Economic Data (FRED)
mejora la capacidad predictiva de modelos de series de tiempo aplicados al dataset de demanda
minorista M5 Walmart (30.490 SKUs × 1.913 días, ~58,3 millones de observaciones). La hipótesis
central (**H₁**) establece que un modelo Temporal Fusion Transformer (TFT) enriquecido con
variables FRED produce una reducción estadísticamente significativa del WRMSSE frente a un
baseline sin covariables exógenas (p < 0.05, bootstrap pareado, B = 1.000). El framework es
completamente reproducible: datos descargables via CLI, entorno conda versionado, y una suite de
tests con cobertura objetivo ≥ 80%. El entregable final incluye un pipeline end-to-end que cubre
ETL, feature engineering, entrenamiento de seis modelos (ARIMA, ETS, LightGBM, TFT, DeepAR,
N-HiTS), reconciliación jerárquica (MinT-OLS/WLS) y una API REST para servir predicciones.

---

## 2. Estructura del Repositorio

```
hierarchical-demand-forecasting/
├── src/                            ← Paquete Python principal (código fuente)
│   ├── __init__.py                 ← Versión del paquete (0.1.0) y metadatos
│   ├── config.py                   ← Configuración centralizada: paths, credenciales, constantes M5, catálogo FRED
│   ├── data/                       ← Submódulo de ingesta y transformación de datos
│   │   ├── __init__.py             ← Documenta los submódulos ETL planeados (Sprint S1)
│   │   ├── download_m5.py          ← Script de descarga idempotente del M5 desde Kaggle (~3 GB)
│   │   └── etl_fred.py             ← Pipeline de ingesta de series macroeconómicas desde FRED API
│   ├── features/                   ← Módulo de ingeniería de features (Sprint S2)
│   │   ├── __init__.py             ← Stub documentado: lags, rolling, calendar, macro FRED
│   │   └── .gitkeep
│   ├── models/                     ← Módulo de modelos de forecasting (Sprints S3–S4)
│   │   ├── __init__.py             ← Stub documentado: baseline, TFT, DeepAR, N-HiTS
│   │   └── .gitkeep
│   ├── evaluation/                 ← Módulo de métricas y evaluación estadística (Sprint S3)
│   │   ├── __init__.py             ← Stub documentado: WRMSSE, RMSSE, bootstrap test
│   │   └── .gitkeep
│   ├── reconciliation/             ← Módulo de reconciliación jerárquica (Sprint S5)
│   │   ├── __init__.py             ← Stub documentado: Bottom-up, Top-down, MinT-OLS/WLS
│   │   └── .gitkeep
│   └── api/                        ← Módulo REST serving (Sprint S6)
│       ├── __init__.py             ← Stub documentado: FastAPI, endpoints /forecast /health /model/info
│       └── .gitkeep
├── tests/                          ← Suite pytest (17 tests, 39% cobertura actual — ver nota §6)
│   ├── __init__.py                 ← Archivo vacío necesario para Python package discovery
│   ├── conftest.py                 ← Fixtures compartidas: rng, synthetic_daily_series, forecast_horizon
│   ├── test_config.py              ← Tests de sanidad para src/config.py (9 tests)
│   ├── test_download_m5.py         ← Tests unitarios para download_m5.py (4 tests, mocks Kaggle)
│   └── test_etl_fred.py            ← Tests unitarios para etl_fred.py (4 tests, mocks FRED)
├── notebooks/                      ← Análisis exploratorios (commitados sin outputs via nbstripout)
│   ├── .gitkeep
│   └── 00_eda_initial.ipynb        ← EDA completo del M5 (10 secciones, 7 figuras generadas)
├── data/                           ← Datos de investigación (NO versionados en Git)
│   ├── .gitkeep
│   ├── raw/                        ← Datos crudos descargados directamente de fuentes
│   │   ├── m5/                     ← M5 Walmart Dataset — PRESENTE (476 MB total, 5 archivos CSV)
│   │   └── fred/                   ← Series FRED — PRESENTE (8 series, 84 obs c/u, 2010–2016)
│   ├── processed/                  ← Feature Store en Parquet (Sprint S2, aún vacío)
│   │   └── .gitkeep
│   └── external/                   ← Datos externos adicionales (futuro uso)
│       └── .gitkeep
├── models/                         ← Checkpoints de modelos entrenados (NO versionados)
│   └── .gitkeep
├── results/                        ← Métricas y outputs de experimentos (NO versionados)
│   ├── .gitkeep
│   └── 00_eda_summary.txt          ← Resumen de hallazgos del EDA inicial
├── figures/                        ← Figuras para la disertación a 300 DPI (NO versionadas)
│   ├── .gitkeep
│   ├── 00_eda_aggregate_sales.png  ← Serie temporal agregada de ventas + descomposición STL
│   ├── 00_eda_events.png           ← Análisis de eventos especiales y SNAP
│   ├── 00_eda_hierarchy.png        ← Diagrama de los 12 niveles jerárquicos del M5
│   ├── 00_eda_prices.png           ← Variabilidad de precios por categoría
│   ├── 00_eda_sales_distribution.png ← Distribución de ventas diarias por SKU
│   ├── 00_eda_stl_decomposition.png ← Descomposición STL (tendencia, estacional, residual)
│   └── 00_eda_zero_rate.png        ← Tasa de ceros por SKU (relevante para RMSSE)
└── docs/                           ← Documentación técnica y académica
    ├── .gitkeep
    └── PROJECT_REFERENCE.md        ← Este archivo
```

**Archivos de configuración en la raíz:**

```
├── environment.yml             ← Entorno conda reproducible (Python 3.11.8 + ~35 dependencias)
├── pyproject.toml              ← Configuración de build, black, isort, mypy, pytest, coverage
├── Makefile                    ← Automatización de tareas (13 targets)
├── .pre-commit-config.yaml     ← Hooks de calidad: black, isort, flake8, nbstripout, detect-secrets
├── .flake8                     ← Configuración de linting (max-line-length=88, ignores compatibles con black)
├── .gitignore                  ← Excluye data/, models/, mlruns/, .env, htmlcov/, __pycache__/
├── .gitattributes              ← Atributos de Git para normalización de line endings
├── .env.example                ← Template de variables de entorno (SÍ versionado)
├── .env                        ← Variables reales con credenciales (NO versionado — en .gitignore)
├── .secrets.baseline           ← Baseline para detect-secrets (generado por make install-hooks)
├── README.md                   ← Portada del proyecto: hipótesis, reproducción rápida, roadmap
└── setup.md                    ← Guía de instalación detallada con solución de problemas
```

---

## 3. Archivos de Configuración — Explicación y Propósito

### environment.yml

**(a) Qué hace:** Define el entorno conda `hierarchical-forecasting` con Python 3.11.8 y todas
las dependencias necesarias para el proyecto. Las dependencias están organizadas en grupos:
científico core (numpy, pandas, scipy, statsmodels), data engineering (pyarrow, polars), machine
learning (scikit-learn, lightgbm), deep learning (pytorch CPU), visualización, notebooks,
herramientas de desarrollo y paquetes pip especializados.

**(b) Por qué existe:** Garantiza reproducibilidad total del entorno. Cualquier persona
que clone el repositorio puede recrear exactamente el mismo entorno con `make setup`. Fija
versiones mínimas para evitar breaking changes (e.g., `numpy>=2.0` tras la actualización de
pytorch-forecasting que lo requiere). La separación CPU/GPU está comentada explícitamente para
facilitar el switch al servidor universitario con CUDA.

**(c) Cuándo tocarlo:** Al agregar una nueva dependencia al proyecto (agregar línea en la sección
correspondiente y ejecutar `make update-env`). Al cambiar a entorno GPU universitario (reemplazar
`cpuonly` por `pytorch-cuda=X.Y`). Al actualizar versiones tras breaking changes.

---

### pyproject.toml

**(a) Qué hace:** Centraliza la configuración de todas las herramientas de desarrollo en un solo
archivo. Incluye: metadatos del paquete (nombre, versión, descripción, keywords), configuración
de `black` (line-length=88, excluye data/, notebooks/), `isort` (perfil black, conoce `src`
como first-party), `mypy` (Python 3.11, permisivo con imports sin stubs), `pytest` (tests en
`tests/`, coverage con fail-under=80, filtros de warnings), y `coverage` (omite tests/ y api/main.py).

**(b) Por qué existe:** Es el estándar moderno PEP 517/518 que reemplaza `setup.py`, `setup.cfg`
y archivos de configuración separados para cada herramienta. Un solo archivo reduce la fricción
de configuración.

**(c) Cuándo tocarlo:** Al ajustar el umbral de cobertura mínima (`--cov-fail-under`). Al
agregar rutas a excluir de cobertura. Al modificar opciones de mypy cuando se integren librerías
con stubs completos. Al incrementar la versión del paquete entre sprints.

---

### .pre-commit-config.yaml

**(a) Qué hace:** Configura 6 hooks que se ejecutan automáticamente antes de cada `git commit`:
(1) hooks estándar pre-commit (trailing whitespace, end-of-file, check-yaml/json/toml, merge
conflicts, debug statements, archivos >5 MB, private keys); (2) `black` con line-length=88;
(3) `isort` con perfil black; (4) `flake8` con dependencia `flake8-docstrings`;
(5) `nbstripout` — elimina outputs y metadatos de ejecución de notebooks antes del commit;
(6) `detect-secrets` — compara contra el baseline para detectar API keys hardcodeadas.

**(b) Por qué existe:** Previene que código mal formateado, secretos, o notebooks con outputs
grandes lleguen al repositorio. El hook `nbstripout` es crítico para reproducibilidad: sin él
los notebooks acumulan outputs con timestamps y outputs específicos de la máquina que generan
diffs ruidosos.

**(c) Cuándo tocarlo:** Al actualizar versiones de los hooks (mantener sincronizado con
environment.yml). Al agregar nuevos hooks. Al modificar los archivos excluidos del scan de
`detect-secrets`.

---

### .flake8

**(a) Qué hace:** Configura el linter flake8 con max-line-length=88 (consistente con black),
ignora E203/W503 (incompatibles con black), E501 (longitud, delegada a black), y D1xx (docstring
warnings en módulos/clases/funciones). Para tests e ignora además S101 (uso de assert, normal
en pytest).

**(b) Por qué existe:** black reformatea el código pero no lintea todos los casos posibles.
flake8 detecta errores semánticos que black no corrige. La configuración alinea flake8 con las
decisiones de estilo de black para evitar conflictos.

**(c) Cuándo tocarlo:** Raramente. Si se agrega un plugin de flake8, listar las reglas ignoradas
de ese plugin aquí.

---

### .gitignore

**(a) Qué hace:** Excluye del versionado: archivos Python compilados (`__pycache__/`, `*.pyc`),
entornos virtuales (`.venv/`, `.env` real), outputs de notebooks (gestionados por nbstripout),
**todos los datos** (`data/raw/*`, `data/processed/*`), modelos entrenados (`models/*`, `*.ckpt`,
`*.pkl`), artifacts de MLflow (`mlruns/`), resultados y figuras (`results/*`, `figures/*`),
outputs de testing (`.coverage`, `htmlcov/`, `.pytest_cache/`), y archivos de IDE.

Los archivos `.gitkeep` de cada directorio vacío sí están incluidos (con reglas de excepción
`!data/raw/.gitkeep`) para mantener la estructura de directorios en el repositorio.

**(b) Por qué existe:** El dataset M5 pesa ~476 MB y las figuras/resultados son derivados
reproducibles. El `.env` contiene credenciales reales. Ninguno de estos debe estar en el
historial de Git.

**(c) Cuándo tocarlo:** Al agregar nuevos tipos de artifacts que no deben versionarse. Al
mover datos a una nueva carpeta.

---

### .env.example

**(a) Qué hace:** Plantilla del archivo `.env` real. Define todas las variables de entorno que
el proyecto consume: `FRED_API_KEY`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, parámetros de MLflow,
paths de directorios (útiles en servidores NFS universitarios), `RANDOM_SEED=42`, y parámetros
de la API REST (Sprint S6). Los valores son placeholders, no credenciales reales.

**(b) Por qué existe:** Documenta el contrato de configuración del proyecto. Sin este archivo
un nuevo colaborador no sabría qué variables de entorno configurar. Al contrario del `.env` real,
este archivo sí se versiona en Git.

**(c) Cuándo tocarlo:** Al agregar una nueva variable de entorno en `src/config.py`. La regla
es: toda variable nueva en config.py debe tener su entrada correspondiente aquí.

---

### Makefile

**(a) Qué hace:** Automatiza todos los comandos del ciclo de vida del proyecto.

**(b) Por qué existe:** Abstrae la complejidad de los comandos individuales. En lugar de
recordar las flags exactas de pytest o la secuencia de comandos para configurar hooks, los
colaboradores usan targets semánticos. También actúa como documentación ejecutable.

**(c) Cuándo tocarlo:** Al agregar nuevos scripts de datos (ej. Census Bureau en S1). Al cambiar
la estructura de directorios de outputs.

**Todos los targets disponibles:**

| Comando | Qué hace | Cuándo usarlo |
|---------|----------|---------------|
| `make help` | Lista todos los targets con descripción breve | Cuando no recuerdas qué targets existen |
| `make setup` | Crea el entorno conda `hierarchical-forecasting` desde `environment.yml` | Primera vez en una nueva máquina |
| `make update-env` | Actualiza el entorno conda existente con `--prune` (elimina paquetes obsoletos) | Después de modificar `environment.yml` |
| `make install-hooks` | Genera `.secrets.baseline` e instala pre-commit hooks (incluye commit-msg hook) | Después de `make setup` en primera configuración |
| `make test` | Ejecuta `pytest tests/ -v` con cobertura (fail-under=80 definido en pyproject.toml) | Antes de cada commit para verificar que nada se rompió |
| `make test-cov` | Igual que `make test` pero genera reporte HTML en `htmlcov/` | Cuando quieres explorar visualmente la cobertura |
| `make lint` | Ejecuta `pre-commit run --all-files` (todos los hooks sobre todos los archivos) | Antes de un PR o para limpiar el código de una vez |
| `make format` | Aplica `black` e `isort` sobre `src/` y `tests/` | Después de escribir código nuevo, antes de commitear |
| `make check-env` | Imprime versiones de 10 librerías clave del stack | Verificar que el entorno está correctamente instalado |
| `make mlflow-ui` | Lanza la UI de MLflow en `http://localhost:5000` | Durante Sprints S3-S5 para comparar experimentos |
| `make clean` | Elimina `__pycache__/`, `.pytest_cache/`, `htmlcov/`, `.coverage`, `*.log` | Cuando el repo está lleno de artifacts temporales |
| `make data` | Ejecuta `data-m5` y `data-fred` en secuencia | Configurar datos por primera vez (o después de `make clean` de datos) |
| `make data-m5` | Verifica integridad del M5; si falla, descarga desde Kaggle (~3 GB) | Primera descarga del M5 o verificación de integridad |
| `make data-fred` | Si `fred_all_series.csv` no existe, ejecuta `etl_fred.py`; si existe, omite | Primera descarga de series FRED |
| `make data-check` | Ejecuta `--check-only` en ambos scripts; solo verifica, no descarga | Confirmar que los datos están íntegros sin re-descargar |

---

## 4. Módulo src/config.py — La Columna Vertebral del Proyecto

### 4.1 Propósito

`src/config.py` es el único punto de entrada para configuración en todo el codebase. Ningún
otro módulo lee variables de entorno directamente. Esta centralización garantiza tres cosas:
(1) un único lugar donde buscar cualquier constante o credencial; (2) que el archivo `.env` se
carga siempre desde la raíz del proyecto, independientemente de desde dónde se ejecute el código;
(3) que las constantes tienen tipos explícitos (`Path`, `str`, `int`, `dict[str, str]`), lo que
permite que mypy detecte usos incorrectos.

### 4.2 Variables de entorno que lee

| Variable | Tipo | Valor default | Propósito |
|----------|------|---------------|-----------|
| `FRED_API_KEY` | `str \| None` | `None` | Autenticación en la API de FRED (St. Louis Fed) |
| `KAGGLE_USERNAME` | `str \| None` | `None` | Usuario de Kaggle para descarga del M5 |
| `KAGGLE_KEY` | `str \| None` | `None` | Token de API de Kaggle |
| `RANDOM_SEED` | `int` | `42` | Semilla global para reproducibilidad (numpy, torch, sklearn) |
| `MLFLOW_TRACKING_URI` | `str` | `./mlruns` | URI del servidor MLflow para tracking de experimentos |
| `MLFLOW_EXPERIMENT_NAME` | `str` | `hierarchical-demand-forecasting` | Nombre del experimento en MLflow |
| `DATA_DIR` | `Path` | `<project_root>/data` | Directorio raíz de datos |
| `RAW_DATA_DIR` | `Path` | `<project_root>/data/raw` | Datos crudos sin procesar |
| `PROCESSED_DATA_DIR` | `Path` | `<project_root>/data/processed` | Feature Store en Parquet |
| `MODELS_DIR` | `Path` | `<project_root>/models` | Checkpoints de modelos entrenados |
| `RESULTS_DIR` | `Path` | `<project_root>/results` | Métricas y outputs de experimentos |
| `FIGURES_DIR` | `Path` | `<project_root>/figures` | Figuras para la disertación (300 DPI) |

### 4.3 Constantes del M5

Las fechas de split son **fijas** según la especificación oficial de la M5 Competition y no
deben modificarse bajo ninguna circunstancia (modificarlas introduciría look-ahead bias o
haría los resultados incomparables con la literatura).

| Constante | Valor | Significado |
|-----------|-------|-------------|
| `M5_TRAIN_END` | `"2014-12-31"` | Último día incluido en el conjunto de entrenamiento |
| `M5_VAL_START` | `"2015-01-01"` | Primer día del conjunto de validación (solo para HPO) |
| `M5_VAL_END` | `"2015-12-31"` | Último día de validación |
| `M5_TEST_START` | `"2016-01-01"` | Primer día del test set — bloqueado hasta evaluación final |
| `M5_TEST_END` | `"2016-06-19"` | Último día del test set |
| `M5_FORECAST_HORIZON` | `28` | Horizonte oficial M5: predecir los próximos 28 días. Este valor lo define la competición porque corresponde a aproximadamente un mes comercial y es el estándar de la literatura de forecasting de retail. |
| `M5_N_HIERARCHICAL_LEVELS` | `12` | Número de niveles de agregación en la jerarquía M5 (ver detalle abajo) |

**Los 12 niveles jerárquicos del M5** son:

| Nivel | Descripción | Nº series |
|-------|-------------|-----------|
| 1 | Total USA | 1 |
| 2 | Por Estado (CA, TX, WI) | 3 |
| 3 | Por Tienda | 10 |
| 4 | Por Categoría (HOBBIES, HOUSEHOLD, FOODS) | 3 |
| 5 | Por Departamento | 7 |
| 6 | Por Estado × Categoría | 9 |
| 7 | Por Estado × Departamento | 21 |
| 8 | Por Tienda × Categoría | 30 |
| 9 | Por Tienda × Departamento | 70 |
| 10 | Por Ítem (SKU) | 3,049 |
| 11 | Por Estado × Ítem | 9,147 |
| 12 | Por Tienda × Ítem (nivel hoja) | 30,490 |

### 4.4 Catálogo FRED — 8 series core

Frecuencia original: mensual. En Sprint S1 se alinearán a frecuencia diaria via forward-fill
con lag de 1 mes para evitar look-ahead bias (el valor del mes `t` se asigna a partir de `t+1`).

| ID | Nombre completo | Por qué es relevante para retail |
|----|----------------|----------------------------------|
| `PCE` | Personal Consumption Expenditures | Mide el gasto total del consumidor — proxy directo de la demanda agregada de retail |
| `CPIAUCSL` | Consumer Price Index (All Urban Consumers) | Inflación general — afecta precios de venta y poder adquisitivo |
| `UNRATE` | Civilian Unemployment Rate | Empleo correlaciona con gasto discrecional; alta sensibilidad en categorías HOBBIES |
| `UMCSENT` | University of Michigan Consumer Sentiment | Expectativas del consumidor — adelanto de cambios en comportamiento de compra |
| `CSUSHPISA` | Case-Shiller U.S. National Home Price Index | Efecto riqueza: apreciación inmobiliaria correlaciona con compras de HOUSEHOLD |
| `TOTALSL` | Total Consumer Credit Outstanding | Crédito al consumo disponible — indicador de capacidad de gasto |
| `RSXFS` | Retail Sales (excl. Motor Vehicles) | Ventas minoristas directamente observadas — colineales pero valiosas como señal adelantada |
| `INDPRO` | Industrial Production Index | Proxy de actividad económica general; cobertura amplia del ciclo económico |

Adicionalmente existe `FRED_EXTENDED_INDICATORS` con 12 series adicionales (DSPIC96, HOUST, M2SL,
T10Y2Y, VIXCLS, DCOILWTICO, USEPUINDXD, JTSJOL, ISRATIO, RETAILIMSA, PPIFIS, DTWEXBGS) basadas
en FRED-MD (McCracken & Ng, 2020), planificadas para completarse en Sprint S1.

### 4.5 Cómo importar desde config en otros módulos

```python
# Importar constantes específicas (forma recomendada)
from src.config import FRED_API_KEY, M5_FORECAST_HORIZON, RANDOM_SEED, RAW_DATA_DIR

# Importar todo el módulo cuando se necesitan muchas constantes
import src.config as cfg
cfg.M5_TRAIN_END      # "2014-12-31"
cfg.FRED_CORE_INDICATORS  # dict con 8 series

# Ejemplo de uso de paths
m5_dir = cfg.RAW_DATA_DIR / "m5"
fred_dir = cfg.RAW_DATA_DIR / "fred"
```

---

## 5. Scripts de Datos

### 5.1 src/data/download_m5.py

**Propósito:** Descarga, descomprime y verifica la integridad del M5 Walmart Dataset (~476 MB
en 5 archivos CSV) desde la API de Kaggle. Es idempotente: si los archivos ya existen y pasan la
verificación de integridad, no re-descarga. Genera y verifica checksums MD5 para detectar
corrupción de datos.

**Funciones:**

| Función | Visibilidad | Parámetros | Retorna | Qué hace |
|---------|------------|-----------|---------|----------|
| `verify_m5_integrity()` | pública | — | `bool` | Verifica existencia, tamaño mínimo y (si existe) checksums MD5 de los 5 archivos M5 |
| `download_m5(force)` | pública | `force: bool = False` | `bool` | Descarga desde Kaggle si no existe o si `force=True`; descomprime, elimina ZIP, guarda checksums, re-verifica |
| `print_summary()` | pública | — | `None` | Imprime tabla formateada con nombre, tamaño en MB y estado (✓/✗) de cada archivo |
| `main()` | pública | — | `None` | Punto de entrada CLI: parsea `--check-only` y `--force` |
| `_setup_kaggle_credentials()` | privada | — | `None` | Crea `~/.kaggle/kaggle.json` con permisos 600 desde variables de entorno |
| `_compute_md5(filepath, chunk_size)` | privada | `filepath: Path`, `chunk_size: int = 8192` | `str` | Calcula MD5 en chunks (evita cargar archivos >100 MB en memoria) |
| `_save_checksums(files)` | privada | `files: list[Path]` | `dict[str, str]` | Calcula MD5 de cada archivo y guarda `checksums_md5.txt` en formato `md5sum(1)` |

**Cómo usarlo desde CLI:**

```bash
# Caso 1: primera vez — verifica primero, descarga si no existe (~3 GB, 10-20 min)
python src/data/download_m5.py

# Caso 2: solo verificar integridad sin descargar nada
python src/data/download_m5.py --check-only

# Caso 3: forzar re-descarga aunque los archivos ya existan
python src/data/download_m5.py --force

# Caso 4: via Makefile (recomendado)
make data-m5        # equivale al Caso 1
make data-check     # equivale al Caso 2 para ambos datasets
```

**Cómo importarlo como módulo:**

```python
from src.data.download_m5 import download_m5, verify_m5_integrity

# Verificar sin descargar
ok = verify_m5_integrity()   # True si todos los archivos existen y tienen tamaño correcto

# Descargar (idempotente — no hace nada si ya existe)
success = download_m5(force=False)

# Forzar re-descarga
success = download_m5(force=True)
```

**Lógica de idempotencia:** Antes de descargar, `download_m5(force=False)` llama a
`verify_m5_integrity()`. Esta función realiza dos niveles de verificación:

- **Nivel 1:** Comprueba que cada uno de los 5 archivos existe y supera su tamaño mínimo definido
  en `M5_EXPECTED_FILES` (50 MB para los CSV grandes, 10 KB para calendar y submission).
- **Nivel 2:** Si `checksums_md5.txt` existe, recalcula el MD5 de cada archivo y lo compara con
  el hash almacenado como referencia.

Si ambos niveles pasan, `download_m5` retorna `True` inmediatamente sin llamar a la API de Kaggle.

**Archivos que genera en `data/raw/m5/`:**

| Archivo | Tamaño aprox. | Descripción |
|---------|--------------|-------------|
| `sales_train_validation.csv` | 114 MB | Ventas diarias de 30.490 SKUs × 1.913 días (training + validación) |
| `sales_train_evaluation.csv` | 116 MB | Igual + 28 días adicionales (para evaluación final) |
| `sell_prices.csv` | 194 MB | Precios de venta semanales por SKU y tienda |
| `calendar.csv` | 101 KB | Calendario con fechas, días especiales, eventos, flags SNAP |
| `sample_submission.csv` | 5.0 MB | Formato de submission esperado por la competición |
| `checksums_md5.txt` | < 1 KB | Hashes MD5 de los 5 archivos CSV para verificación futura |

**Nota:** El ZIP `m5-forecasting-accuracy.zip` (46 MB) se elimina automáticamente tras la
descompresión para ahorrar espacio.

---

### 5.2 src/data/etl_fred.py

**Propósito:** Descarga series macroeconómicas del Federal Reserve Economic Data (FRED) via la
librería `fredapi`. Soporta descarga de los 8 indicadores core o los 20 extendidos, con
idempotencia (si `fred_all_series.csv` ya existe, lo carga sin llamar a la API), guardado
individual por serie, reporte de calidad y verificación de integridad. Importa `FRED_API_KEY`
y los catálogos de series desde `src.config`.

**Funciones:**

| Función | Visibilidad | Parámetros | Retorna | Qué hace |
|---------|------------|-----------|---------|----------|
| `download_series(fred, series_id, start, end)` | pública | `fred: Fred`, `series_id: str`, `start: str`, `end: str` | `pd.Series \| None` | Descarga una serie FRED; retorna None si falla (tolerante a errores) |
| `download_all_series(indicators, force)` | pública | `indicators: dict[str,str]`, `force: bool = False` | `pd.DataFrame` | Descarga todas las series del catálogo; idempotente; guarda CSVs individuales y combinado |
| `generate_download_report(df)` | pública | `df: pd.DataFrame` | `str` | Genera tabla formateada con estadísticas por serie (obs, rango, % nulos) |
| `verify_fred_integrity()` | pública | — | `bool` | Verifica existencia del CSV, columnas core presentes y rango de fechas correcto |
| `print_summary(df)` | pública | `df: pd.DataFrame` | `None` | Imprime tabla con obs, mín, máx y media por serie |
| `main()` | pública | — | `None` | CLI con `--check-only`, `--force` y `--extended` |
| `_get_fred_client()` | privada | — | `Fred` | Crea cliente FRED autenticado; lanza EnvironmentError si falta FRED_API_KEY |

**Cómo usarlo desde CLI:**

```bash
# Caso 1: descargar 8 indicadores core (idempotente)
python src/data/etl_fred.py

# Caso 2: solo verificar integridad
python src/data/etl_fred.py --check-only

# Caso 3: forzar re-descarga
python src/data/etl_fred.py --force

# Caso 4: descargar los 20 indicadores extendidos
python src/data/etl_fred.py --extended

# Caso 5: via Makefile
make data-fred      # equivale al Caso 1
make data-check     # verifica integridad de ambos datasets
```

**Cómo importarlo como módulo:**

```python
from src.data.etl_fred import download_all_series, verify_fred_integrity
from src.config import FRED_CORE_INDICATORS, FRED_EXTENDED_INDICATORS

# Cargar datos (descarga si no existen, carga si ya existen)
df = download_all_series(FRED_CORE_INDICATORS, force=False)
# df tiene columnas: PCE, CPIAUCSL, UNRATE, UMCSENT, CSUSHPISA, TOTALSL, RSXFS, INDPRO
# índice: DatetimeIndex mensual 2010-01-01 → 2016-12-01

# Verificar integridad
ok = verify_fred_integrity()
```

**Lógica de idempotencia:** `download_all_series(force=False)` comprueba si
`data/raw/fred/fred_all_series.csv` existe. Si existe, lo carga con `pd.read_csv` y lo retorna
directamente sin ninguna llamada a la API de FRED. `verify_fred_integrity()` hace además tres
checks: existencia del archivo, presencia de todas las columnas core, y rango de fechas.

**Archivos que genera en `data/raw/fred/`:**

| Archivo | Descripción |
|---------|-------------|
| `fred_all_series.csv` | DataFrame combinado (8 columnas × ~84 filas, índice=fecha) |
| `PCE.csv`, `CPIAUCSL.csv`, ... | Una serie por archivo (84 observaciones, 2010–2016) |
| `download_report.txt` | Tabla con estadísticas de calidad de cada serie descargada |

**Rango de fechas:** `FRED_START_DATE = "2010-01-01"` hasta `FRED_END_DATE = "2016-12-31"`.
Estas fechas cubren desde antes del inicio del M5 training set (2011-01-29) hasta después del
test set (2016-06-19), proporcionando contexto macroeconómico completo para todo el dataset.

---

## 6. Suite de Tests

**Filosofía:** Los tests existen desde Sprint S0, antes de tener modelos entrenados, por dos
razones. Primero, las constantes de configuración (`M5_FORECAST_HORIZON=28`, fechas de split,
catálogo FRED) son invariantes críticas del experimento — un cambio accidental en ellas
invalidaría toda la comparación con la literatura. Segundo, los scripts de datos son la
fundación sobre la que se construirá todo el pipeline; verificar su comportamiento (incluyendo
idempotencia y manejo de errores) antes de integrar datos reales previene bugs silenciosos.
Los tests usan mocks para no depender de credenciales ni datos reales en CI/CD.

**Nota sobre cobertura actual:** La cobertura total es 39% (vs. objetivo 80%). Esto se debe a
que `download_m5.py` y `etl_fred.py` tienen paths de código que requieren Kaggle/FRED reales
(el proceso de descarga, descompresión, etc.). Los mocks cubren el flujo idempotente y los casos
de error, pero no el happy path completo de descarga. Esta brecha se cerrará en Sprint S1 al
agregar tests de integración con datos sintéticos o fixtures de archivos reales.

---

### tests/conftest.py

Fixtures compartidas entre todos los archivos de test:

| Fixture | Scope | Qué genera | Por qué es compartida |
|---------|-------|-----------|----------------------|
| `rng` | `session` | `np.random.Generator` con seed=42 (de `RANDOM_SEED`) | Genera números aleatorios reproducibles sin estado global |
| `synthetic_daily_series` | `session` | `pd.DataFrame` con 10 SKUs × 365 días, columnas: `item_id`, `store_id`, `date`, `sales` | Evita descargar el M5 real (3 GB) en CI. Simula la tasa de ceros del M5 (~30%) |
| `forecast_horizon` | `session` | `int = 28` (de `M5_FORECAST_HORIZON`) | Encapsula la constante para tests que construyen ventanas de predicción |

El scope `session` significa que cada fixture se instancia **una sola vez** por ejecución de
pytest, compartiendo el resultado entre todos los tests que lo solicitan. Es eficiente para
DataFrames que son costosos de construir.

---

### tests/test_config.py

| Test | Clase | Qué verifica | Por qué es importante |
|------|-------|-------------|----------------------|
| `test_project_root_exists` | `TestProjectPaths` | `PROJECT_ROOT` es un directorio que existe en disco | Garantiza que la carga de `.env` funciona independientemente del working directory |
| `test_data_subdirectories_exist` | `TestProjectPaths` | `DATA_DIR`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR` son instancias de `Path` | Detecta si alguien reemplazó los paths por strings |
| `test_forecast_horizon` | `TestM5Constants` | `M5_FORECAST_HORIZON == 28` | Cambiar accidentalmente este valor afecta toda la evaluación |
| `test_hierarchical_levels` | `TestM5Constants` | `M5_N_HIERARCHICAL_LEVELS == 12` | Confirma que el número de niveles coincide con la especificación M5 |
| `test_temporal_split_order` | `TestM5Constants` | `TRAIN_END < VAL_START`, `VAL_END < TEST_START`, `TEST_START < TEST_END` | El split debe ser estrictamente cronológico o hay look-ahead bias |
| `test_no_data_leakage_in_split_definition` | `TestM5Constants` | `TEST_START > VAL_END` | Condición mínima de ausencia de look-ahead bias en la evaluación final |
| `test_core_indicators_not_empty` | `TestFredIndicators` | `len(FRED_CORE_INDICATORS) == 8` | Verifica que el catálogo tiene exactamente las 8 series del plan |
| `test_core_indicators_are_subset_of_extended` | `TestFredIndicators` | `core_keys ⊆ extended_keys` | El set extendido siempre debe incluir el core; si alguien modifica uno sin el otro, falla |
| `test_required_fred_series_present` | `TestFredIndicators` | `{CPIAUCSL, UNRATE, UMCSENT, PCE, RSXFS} ⊆ core_keys` | Las 5 series con mayor justificación teórica para retail no pueden eliminarse |

---

### tests/test_download_m5.py

| Test | Qué verifica | Técnica |
|------|-------------|---------|
| `test_compute_md5_consistency` | `_compute_md5` produce el hash MD5 correcto para contenido binario conocido | Escribe bytes conocidos en `tmp_path`, compara con `hashlib.md5` directo |
| `test_verify_m5_integrity_missing_files` | `verify_m5_integrity` retorna `False` si los archivos no existen | `patch("src.data.download_m5.RAW_M5_DIR", tmp_path)` con directorio vacío |
| `test_setup_kaggle_credentials_missing_env` | `_setup_kaggle_credentials` lanza `EnvironmentError` si faltan variables | `patch.dict("os.environ", {}, clear=True)` + verifica mensaje de error con regex |
| `test_download_m5_idempotent` | `download_m5(force=False)` no llama a `_setup_kaggle_credentials` si los datos existen | `patch verify_m5_integrity return_value=True`, verifica `mock_creds.assert_not_called()` |

---

### tests/test_etl_fred.py

| Test | Qué verifica | Técnica |
|------|-------------|---------|
| `test_download_series_invalid_key` | `download_series` retorna `None` con API key inválida (no lanza excepción) | Crea `Fred(api_key="test_invalid")` <!-- pragma: allowlist secret -->, verifica `result is None` — documenta la tolerancia a fallos |
| `test_verify_fred_integrity_missing_file` | `verify_fred_integrity` retorna `False` si `fred_all_series.csv` no existe | `patch RAW_FRED_DIR` a `tmp_path` vacío |
| `test_generate_report_columns` | El reporte incluye los IDs de las columnas descargadas | DataFrame sintético con 3 series, verifica que aparecen en el string del reporte |
| `test_download_all_series_idempotent` | Si el CSV existe, carga sin llamar a `_get_fred_client` | Crea CSV en `tmp_path`, patch `RAW_FRED_DIR`, verifica `mock_client.assert_not_called()` |

**Cómo ejecutar los tests:**

```bash
make test                                    # todos los tests con cobertura (fail-under=80)
pytest tests/test_config.py -v               # solo test_config
pytest tests/test_download_m5.py -v         # solo tests de descarga M5
pytest tests/ -k "integrity" -v             # tests cuyo nombre contiene "integrity"
pytest tests/ -k "idempotent" -v            # tests de idempotencia
pytest tests/ --no-cov -v                   # sin cobertura (ignora fail-under=80)
```

**Cobertura actual (2026-06-18, 17 tests pasados):**

```
Name                             Stmts   Miss  Cover   Missing
--------------------------------------------------------------
src/__init__.py                      2      0   100%
src/api/__init__.py                  0      0   100%
src/config.py                       27      0   100%
src/data/__init__.py                 0      0   100%
src/data/download_m5.py            150    106    29%   71-78,114-126,154-192,222-262,271-334
src/data/etl_fred.py               143     89    38%   63-68,99-100,138-177,256-289,301-369
src/evaluation/__init__.py           0      0   100%
src/features/__init__.py             0      0   100%
src/models/__init__.py               0      0   100%
src/reconciliation/__init__.py       0      0   100%
--------------------------------------------------------------
TOTAL                              322    195    39%
```

La cobertura está por debajo del 80% definido en `pyproject.toml`. `pytest` reporta error de
salida pero los 17 tests pasan. Las líneas no cubiertas en `download_m5.py` y `etl_fred.py`
corresponden a los flujos de descarga real (Kaggle/FRED) que requieren credenciales válidas y
red externa.

---

## 7. Datos Descargados

### M5 Dataset — Estado: PRESENTE

Directorio: `data/raw/m5/`

| Archivo | Tamaño | Descripción |
|---------|--------|-------------|
| `sales_train_validation.csv` | 114 MB | Ventas diarias de 30.490 SKUs en formato wide (columnas d_1 a d_1913) |
| `sales_train_evaluation.csv` | 116 MB | Idem con 28 días adicionales de evaluación |
| `sell_prices.csv` | 194 MB | Precios semanales de venta por ítem y tienda |
| `calendar.csv` | 101 KB | 1969 días con fechas, weekday, mes, año, SNAP flags, eventos especiales |
| `sample_submission.csv` | 5.0 MB | Formato de entrega esperado por la competición Kaggle |
| `checksums_md5.txt` | < 1 KB | Hashes MD5 de los 5 archivos para verificación futura |

**Nota:** El ZIP original (`m5-forecasting-accuracy.zip`, 46 MB) también está presente en el
directorio, lo que indica que se realizó la descarga pero aún no se eliminó el ZIP. Esto es un
estado intermedio válido; el siguiente `make data-m5` lo detectará como ya descargado.

---

### FRED Series — Estado: PRESENTE

Directorio: `data/raw/fred/`

| Archivo | Obs | Rango de fechas | Descripción |
|---------|-----|----------------|-------------|
| `PCE.csv` | 84 | 2010-01-01 → 2016-12-01 | Personal Consumption Expenditures |
| `CPIAUCSL.csv` | 84 | 2010-01-01 → 2016-12-01 | Consumer Price Index |
| `UNRATE.csv` | 84 | 2010-01-01 → 2016-12-01 | Unemployment Rate |
| `UMCSENT.csv` | 84 | 2010-01-01 → 2016-12-01 | Michigan Consumer Sentiment |
| `CSUSHPISA.csv` | 84 | 2010-01-01 → 2016-12-01 | Case-Shiller Home Price Index |
| `TOTALSL.csv` | 84 | 2010-01-01 → 2016-12-01 | Total Consumer Credit |
| `RSXFS.csv` | 84 | 2010-01-01 → 2016-12-01 | Retail Sales (excl. autos) |
| `INDPRO.csv` | 84 | 2010-01-01 → 2016-12-01 | Industrial Production Index |
| `fred_all_series.csv` | 84 filas × 8 cols | 2010-01-01 → 2016-12-01 | Dataset combinado de las 8 series |
| `download_report.txt` | — | — | Reporte de calidad: 0% de nulos en todas las series |

**Estado de calidad:** Las 8 series tienen 84 observaciones cada una (exactamente 84 meses de
2010-01 a 2016-12), sin valores nulos (0.0% en todas las series según `download_report.txt`).

---

## 8. Notebooks

### notebooks/00_eda_initial.ipynb

El notebook de EDA inicial está completo y fue ejecutado el 2026-06-18. Se commitea sin outputs
gracias al hook `nbstripout`.

**Secciones del notebook:**

| Sección | Qué analiza |
|---------|------------|
| Setup e importaciones | Carga de las 3 fuentes del M5 (sales, calendar, prices) desde `data/raw/m5/` |
| 1. Estructura del Dataset | Shape de cada DataFrame, tipos de columnas, primeras filas |
| 2. Jerarquía del M5 | Diagrama de los 12 niveles de agregación con el número de series por nivel |
| 3. Distribución de Ventas | Histograma de ventas diarias por SKU, análisis de outliers |
| 4. Tasa de Ceros | Distribución de la proporción de días con cero ventas por SKU (crítico para RMSSE) |
| 5. Calidad de Datos | Verificación de valores faltantes en las 3 fuentes |
| 6. Análisis Temporal | Serie temporal de ventas agregadas + descomposición STL (tendencia, estacional, residual) |
| 7. Eventos Especiales y SNAP | Top-10 eventos por frecuencia; impacto de SNAP por estado |
| 8. Variabilidad de Precios | Coeficiente de variación de precios por categoría |
| 9. Hallazgos y Conclusiones | Resumen impreso de 7 hallazgos clave |
| 10. Implicaciones para el Pipeline | Tabla de hallazgos → implicaciones metodológicas → sprint afectado |

**Hallazgos clave del EDA (de `results/00_eda_summary.txt`):**

- **Escala:** 30.490 series × 1.913 días = **58,3 M observaciones**
- **Tasa de ceros:** 78,4% de las series tienen >50% de días con cero ventas (implica RMSSE ajustado)
- **Distribución:** mediana 2,0 unidades/SKU/día (distribución fuertemente asimétrica)
- **Estacionalidad:** componente anual clara (STL confirma ciclo de 365 días)
- **Eventos:** impacto de -5,3% en ventas promedio (p ≥ 0.05, no significativo globalmente)
- **SNAP:** efecto positivo significativo (+8.5% CA, +9.8% TX, +10.1% WI)
- **Precios:** mayor coeficiente de variación en categoría FOODS

**Figuras generadas en `figures/`:**

| Archivo | Qué muestra |
|---------|------------|
| `00_eda_aggregate_sales.png` | Serie temporal de ventas diarias agregadas (Total USA) |
| `00_eda_stl_decomposition.png` | Descomposición STL: tendencia, estacionalidad anual, residual |
| `00_eda_hierarchy.png` | Diagrama de los 12 niveles jerárquicos con conteo de series |
| `00_eda_sales_distribution.png` | Distribución de ventas por SKU con log-scale |
| `00_eda_zero_rate.png` | Histograma de tasa de ceros por SKU |
| `00_eda_events.png` | Frecuencia de eventos especiales + impacto de SNAP por estado |
| `00_eda_prices.png` | Coeficiente de variación de precios por categoría |

---

## 9. Historial de Commits

```
fd200fb feat(S0): add initial M5 EDA notebook
9b6ab04 feat(S0): add etl_fred.py — FRED API ingestion pipeline
a6af1a3 feat(S0): add download_m5.py script and Makefile data targets
474a300 fix(S0): update numpy constraint to >= 2.0, stack compatible as of June 2026
c1d8235 chore(S0): initialize repository structure and reproducible environment
```

| Commit | Descripción de lo que cambió |
|--------|------------------------------|
| `c1d8235` | Estructura inicial completa: `src/`, `tests/`, `notebooks/`, `data/`, `models/`, `results/`, `figures/`, `docs/` con sus `.gitkeep`. Archivos de configuración: `environment.yml`, `pyproject.toml`, `.pre-commit-config.yaml`, `.flake8`, `.gitignore`, `.env.example`, `Makefile` base, `README.md`, `setup.md`. `src/config.py` con todas las constantes M5 y catálogo FRED. `tests/conftest.py` y `tests/test_config.py` (9 tests). |
| `474a300` | Corrección del constraint de numpy en `environment.yml`: cambió de `<2.0` a `>=2.0` porque `pytorch-forecasting` a partir de versión compatible con PyTorch 2.1 ya soporta numpy 2.x (junio 2026). |
| `a6af1a3` | `src/data/download_m5.py` completo con 7 funciones, CLI con `--check-only`/`--force`, verificación MD5 en dos niveles. `tests/test_download_m5.py` (4 tests). Targets `data-m5`, `data-fred`, `data-check`, `data` agregados al Makefile. |
| `9b6ab04` | `src/data/etl_fred.py` completo con 7 funciones, CLI con `--check-only`/`--force`/`--extended`, reporte de calidad, verificación de integridad. `tests/test_etl_fred.py` (4 tests). |
| `fd200fb` | `notebooks/00_eda_initial.ipynb` con 10 secciones de análisis exploratorio, 7 figuras generadas en `figures/`, resumen de hallazgos en `results/00_eda_summary.txt`. |

---

## 10. Guía de Inicio Rápido

### Escenario A: Primera vez en esta máquina (~20–30 minutos)

```bash
# 1. Clonar el repositorio (< 1 min — el repo es pequeño; los datos no están versionados)
git clone <URL-del-repositorio>
cd hierarchical-demand-forecasting

# 2. Crear el entorno conda (5–15 min dependiendo de la velocidad de descarga)
make setup
conda activate hierarchical-forecasting

# 3. Configurar credenciales de API
cp .env.example .env
# Editar .env con tu editor preferido:
#   FRED_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
#   KAGGLE_USERNAME=tu_usuario_kaggle
#   KAGGLE_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# 4. Instalar pre-commit hooks (< 1 min)
make install-hooks

# 5. Verificar que el stack está correctamente instalado (< 30 seg)
make check-env
# Salida esperada: versiones de numpy, pandas, torch, etc. sin errores

# 6. Ejecutar la suite de tests (< 30 seg)
make test
# Nota: 17 tests pasarán; pytest reportará error de cobertura (<80%)
# Esto es esperado y se resolverá en Sprint S1.
# Para ignorar el error de cobertura: pytest tests/ -v --no-cov

# 7. Descargar los datos (~15–20 min para M5, ~1 min para FRED)
make data
# Requiere: KAGGLE_USERNAME y KAGGLE_KEY configuradas en .env para el M5
# Requiere: FRED_API_KEY configurada para FRED

# 8. Verificar integridad de los datos descargados (< 2 min)
make data-check

# 9. Abrir el notebook de EDA para explorar los datos
conda activate hierarchical-forecasting  # si no está activado
jupyter lab notebooks/00_eda_initial.ipynb
```

---

### Escenario B: Retomar trabajo en una máquina ya configurada (~2 min)

```bash
# 1. Activar el entorno
conda activate hierarchical-forecasting

# 2. Verificar estado del repositorio
git status
git log --oneline -5

# 3. Verificar que los datos siguen íntegros
make data-check

# 4. Ejecutar tests antes de trabajar
make test

# 5. Continuar con el trabajo
```

---

### Escenario C: Algo falló, reconstruir el entorno desde cero

```bash
# 1. Limpiar artifacts temporales de Python/pytest
make clean

# 2. Eliminar el entorno conda y recrearlo
conda deactivate
conda env remove -n hierarchical-forecasting
make setup
conda activate hierarchical-forecasting

# 3. Reinstalar hooks (se pierden al eliminar el entorno)
make install-hooks

# 4. Verificar entorno
make check-env

# 5. Los datos en data/raw/ no se tocan — solo verificar integridad
make data-check
# Si los datos están corruptos o faltan:
make data    # re-descarga solo lo que falta (idempotente)
# Si quieres re-descargar todo desde cero:
python src/data/download_m5.py --force
python src/data/etl_fred.py --force

# 6. Verificar que todo funciona
make test
```

---

## 11. Estado Actual y Próximos Pasos

### Completado en Sprint S0 (03–16 Jun 2026):

- ✓ Estructura de directorios del repositorio
- ✓ `environment.yml` con 35+ dependencias (Python 3.11.8, PyTorch CPU, stack Nixtla)
- ✓ `pyproject.toml` con configuración de black, isort, mypy, pytest y coverage
- ✓ `.pre-commit-config.yaml` con 6 hooks (black, isort, flake8, nbstripout, detect-secrets, pre-commit-hooks)
- ✓ `src/config.py` — configuración centralizada con constantes M5, catálogo FRED core y extendido
- ✓ `src/data/download_m5.py` — descarga idempotente del M5 con verificación MD5 en dos niveles
- ✓ `src/data/etl_fred.py` — pipeline de ingesta FRED con soporte core/extendido y reporte de calidad
- ✓ Suite de tests: 17 tests en 3 archivos, todos pasando
- ✓ `tests/conftest.py` con fixtures compartidas (rng, synthetic_daily_series, forecast_horizon)
- ✓ M5 Dataset descargado (~476 MB)
- ✓ FRED Series descargadas (8 series core, 2010–2016, 0% nulos)
- ✓ `notebooks/00_eda_initial.ipynb` — EDA inicial con 10 secciones y 7 figuras
- ✓ `results/00_eda_summary.txt` — resumen de 7 hallazgos clave del EDA

### Pendiente en Sprint S0:

- ⬜ El ZIP `m5-forecasting-accuracy.zip` (46 MB) en `data/raw/m5/` no se eliminó tras la descarga — verificar si es un artifact de una descarga parcial.

### Sprint S1 — Lo que viene (17 Jun – 07 Jul 2026):

Basado en los stubs documentados en `src/data/__init__.py`, el Sprint S1 construirá:

**ETL M5 (`etl_m5.py`):** Transformación del formato wide (`d_1`...`d_1913`) a formato long
(una fila por SKU × día), merge con calendario y precios, validación de esquema con pandera,
guardado en Parquet en `data/processed/`.

**ETL FRED mejorado:** Alineación de las series mensuales a frecuencia diaria via forward-fill
con lag de 1 mes (anti look-ahead bias), merge con el dataset M5 procesado.

**Stubs a implementar:** `src/data/etl_m5.py` (pipeline M5 completo), posiblemente
`src/data/etl_census.py` (datos demográficos de Census Bureau mencionados en README).

**Tests adicionales:** Ampliar cobertura de `download_m5.py` y `etl_fred.py` para superar el
umbral del 80% requerido por `pyproject.toml`.

---

## 12. Glosario Técnico

| Término | Definición en contexto de esta disertación |
|---------|--------------------------------------------|
| **WRMSSE** | Weighted Root Mean Squared Scaled Error — métrica oficial de la M5 Competition. Penaliza más los errores en series de alto volumen de ventas (ponderación por volumen). Es el objetivo de optimización de H₁. |
| **RMSSE** | Root Mean Squared Scaled Error — versión sin ponderación del WRMSSE. El denominador usa el MAE en el conjunto de entrenamiento para escalar el error, lo que hace que el error sea 0 para una serie completamente plana. Relevante para series con alta tasa de ceros. |
| **Look-ahead bias** | Error metodológico donde información del futuro se filtra al modelo durante el entrenamiento o la generación de features. En este proyecto se evita: (1) usando splits temporales estrictos definidos como constantes en `config.py`, (2) aplicando un lag de 1 mes al forward-fill de series FRED. |
| **Feature Store** | Repositorio centralizado de features computadas y guardadas en Parquet en `data/processed/`. Evita recomputar lags y agregaciones costosas en cada experimento. Se construirá en Sprint S2. |
| **Reconciliación jerárquica** | Proceso de ajustar predicciones generadas en distintos niveles de la jerarquía para que sean coherentes (las predicciones de nivel inferior sumen a las de nivel superior). Se implementará en Sprint S5. |
| **MinT** | Minimum Trace — método óptimo de reconciliación jerárquica (Wickramasuriya et al., 2019). Minimiza la traza de la matriz de varianza-covarianza del error de reconciliación. Variantes: MinT-OLS y MinT-WLS. |
| **TFT** | Temporal Fusion Transformer (Lim et al., 2021) — arquitectura de deep learning para series temporales que integra attention mechanisms con LSTMs. Es el modelo experimental principal (configuraciones A, B, C, D con y sin covariables FRED). |
| **DeepAR** | Modelo probabilístico de forecasting basado en RNNs (Salinas et al., 2020), parte del ecosistema Amazon. Modela directamente la distribución de la demanda, útil para la alta tasa de ceros del M5. |
| **N-HiTS** | Neural Hierarchical Interpolation for Time Series (Challu et al., 2023) — modelo de la librería Nixtla. Usa interpolación jerárquica multi-escala para capturar estacionalidades de distintas frecuencias. |
| **Idempotente** | Propiedad de un script o función que produce el mismo resultado sin efectos secundarios adicionales si se ejecuta múltiples veces. Tanto `download_m5.py` como `etl_fred.py` son idempotentes: si los datos ya existen, no re-descargan. |
| **Sprint** | Período de trabajo de 2–3 semanas con entregables definidos. El proyecto tiene 9 sprints (S0–S8) desde junio hasta noviembre 2026. Cada sprint tiene un prefijo en los commits (e.g., `feat(S0):`, `fix(S1):`). |
| **Gate bloqueante** | Condición que debe satisfacerse antes de avanzar al siguiente sprint. Ejemplo: la cobertura de tests ≥ 80% es un gate para S1. Si no se alcanza, no se avanza hasta resolverlo. |
| **Bootstrap pareado** | Método estadístico no paramétrico para testear H₁. Se generan B=1.000 muestras bootstrap del error de predicción de los dos modelos (con y sin FRED), calculando la distribución del ΔWRMSSE para obtener un p-valor sin suponer normalidad. |
| **pandera** | Librería de validación de esquemas para DataFrames pandas/polars. Se usará en Sprint S1 para validar que los DataFrames procesados tienen los tipos, rangos y ausencia de nulos esperados antes de guardarlos en Parquet. |
| **SNAP** | Supplemental Nutrition Assistance Program — programa de asistencia alimentaria de EE.UU. El calendario M5 incluye flags de días SNAP por estado (CA, TX, WI), que correlacionan con picos de ventas en categoría FOODS. |
| **forward-fill con lag** | Técnica para alinear series mensuales (FRED) a frecuencia diaria sin look-ahead bias: el valor del mes `t` se propaga a todos los días del mes `t+1` en adelante, no del mes `t`. Así nunca se usa información que "aún no existiría" en la fecha de predicción. |

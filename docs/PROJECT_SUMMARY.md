# Resumen del proyecto: documento de cierre

**Pronóstico jerárquico de demanda en el M5 de Walmart con y sin variables macroeconómicas (FRED)**
Disertación de la Maestría en Ciencia de Datos (USFQ), Fernando Escobar. Director: Alejandro Proaño.

Este documento consolida el proyecto en un solo lugar: qué se preguntó, con qué datos, cómo se construyó el pipeline, qué se decidió y descubrió por el camino, qué cifras son las oficiales y cómo reproducirlas. Toda cifra procede de los artefactos versionados de `results/` (CSV y JSON). Cuando el registro de diseño y los artefactos discrepan, prevalecen los artefactos y la discrepancia se explica donde corresponde. Los identificadores `D-xx` (decisiones) y `H-xx` (hallazgos) remiten al registro de diseño, que no está en el árbol de trabajo sino en el tag git `design-log` (sección 9).

## 1. Propósito, preguntas de investigación e hipótesis

El proyecto es un experimento controlado: la arquitectura, los hiperparámetros, las particiones y la métrica se mantienen fijos, y solo cambia el conjunto de variables de entrada. Se mide si 20 indicadores macroeconómicos de FRED mejoran el pronóstico a 28 días de la jerarquía de ventas del M5, con un pipeline que controla la fuga de información de principio a fin (datos, variables, modelos, evaluación y reconciliación jerárquica).

| Id | Pregunta / hipótesis | Estado |
|---|---|---|
| RQ1 (principal) | ¿Incorporar indicadores macro de FRED en un TFT produce una mejora estadísticamente significativa del WRMSSE frente al mismo modelo sin ellos? | Respondida: no. La macro empeora el TFT. |
| H₁ | WRMSSE(TFT B) < WRMSSE(TFT A), con p < 0,05 mediante bootstrap pareado (1.000 réplicas) | **Rechazada** en validación (gate) y en prueba 2016 (+24,4 %); el rechazo es robusto al defecto de inferencia H-25 (+6,3 %) |
| RQ3 (secundaria) | ¿Qué indicadores FRED aportan mayor capacidad predictiva incremental (información mutua y SHAP)? | Respondida: ninguno de forma clara; solo 2 de 20 superan el filtro y las 40 columnas macro suman 3,2 % de la importancia SHAP |
| RQ2 / H₂ | API REST con latencia p95 < 200 ms y reproducción completa < 4 h | **Retirada** (D-32, aceptada por el director el 2026-10-13) |
| Pregunta de S5 (hipótesis de trabajo, no formal) | ¿Reconciliar con bases agregadas comunes y sin macro corrige el daño de la macro? | Respondida: no corrige el efecto; lo neutraliza sustituyendo los agregados |

Configuraciones de entrada: **A** (historia de ventas, calendario, precio y SNAP; control), **B** (A más 20 indicadores FRED en dos transformaciones, `_z` e `_yoy`: 40 columnas; tratamiento) y **C** (A más los indicadores seleccionados por información mutua; solo LightGBM, evidencia de RQ3). Tamaños en LightGBM: A 36 variables, B 76, C 40. En el TFT, A tiene 15 `futr_exog` y B 55.

**Estado: cerrado.** Los resultados de prueba 2016 están congelados y protegidos por tres archivos centinela que impiden repetir la evaluación: `results/test_results.csv`, `results/reconciliation_test.csv` y `results/h25_sensitivity_test.csv`. No deben borrarse ni regenerarse. Cualquier cambio de código posterior (por ejemplo, la corrección de `predict_windows`, D-31) afecta solo a corridas futuras. Según `PROJECT_REFERENCE.md`, la validación formal por el director de D-24, H-22 a H-28, D-30 y D-31 sigue anotada como pendiente; D-32 ya fue aceptada.

## 2. Datos y particiones

### 2.1 Fuentes

- **M5 (Walmart).** 30.490 series ítem × tienda (hojas), 1.941 días de ventas (`d_1` = 2011-01-29 hasta `d_1941` = 2016-05-22). Los 28 días finales de la especificación oficial (`d_1942` a `d_1969`, hasta 2016-06-19) no están en los archivos públicos (H-01).
- **FRED.** 20 series mensuales o diarias (8 núcleo: PCE, CPIAUCSL, UNRATE, UMCSENT, CSUSHPISA, TOTALSL, RSXFS, INDPRO; 12 extendidas basadas en FRED-MD, D-04). Cada una genera dos columnas, `_z` (z-score ajustado solo con train) e `_yoy` (variación interanual): 40 columnas macro. El US Census Bureau (MARTS) se integró y luego se retiró del alcance (D-22).
- **Jerarquía de 12 niveles** (`src/evaluation/hierarchy.py`), con **42.840 series** en total (verificado: la suma de los conteos por nivel es 42.840).

| Nivel | Agregación | Series | Nivel | Agregación | Series |
|---|---|---:|---|---|---:|
| L1 | Total | 1 | L7 | Estado × departamento | 21 |
| L2 | Estado | 3 | L8 | Tienda × categoría | 30 |
| L3 | Tienda | 10 | L9 | Tienda × departamento | 70 |
| L4 | Categoría | 3 | L10 | Ítem | 3.049 |
| L5 | Departamento | 7 | L11 | Ítem × estado | 9.147 |
| L6 | Estado × categoría | 9 | L12 | Ítem × tienda (hoja) | 30.490 |

Los niveles L1 a L9 suman 154 series y concentran el 75 % del peso del WRMSSE (cada nivel pesa 1/12).

### 2.2 Particiones temporales (fechas de `src/config.py` y `src/models/splits.py`)

| Partición | Rango | Protocolo |
|---|---|---|
| Entrenamiento | 2012-02-01 (`MODEL_TRAIN_START_EFFECTIVE`, D-16) a 2014-12-31 (`M5_TRAIN_END`) | Los datos desde 2011-01-29 existen, pero las primeras filas se descartan por el calentamiento de `sales_lag_365` y del macro con rezago (D-14, D-16). Solo filas con `is_active = 1` (D-13, D-17) |
| Validación | 2015-01-01 a 2015-12-31 | 13 ventanas rodantes de 28 días (apiladas): primer origen 2015-01-01 (objetivo 2015-01-02 a 2015-01-29), último origen 2015-12-03 (objetivo 2015-12-04 a 2015-12-31). Cubren 364 de los 365 días |
| Prueba | 2016-01-01 a 2016-05-22 (`M5_TEST_N_DAYS = 143`) | 5 ventanas de 28 días: primer origen 2016-01-03 (objetivo 2016-01-04 a 2016-01-31), último origen 2016-04-24 (objetivo 2016-04-25 a 2016-05-22). Son **140 días evaluados** dentro de los 143 días calendario; los 3 primeros días (2016-01-01 a 2016-01-03) quedan fuera de las ventanas |

Para la prueba, el TFT se reajusta con datos hasta 2015-12-31, usando los últimos 56 días de 2015 como holdout de parada temprana (D-28). LightGBM se reentrena hasta 2015-12-31 sin parada temprana y con el número de árboles de la validación (A tweedie 136, A regression 331, B tweedie 133, B regression 312). Los pesos y escalas del WRMSSE se calculan por separado para `validation` (hasta 2014-12-31) y `test` (hasta 2015-12-31), `results/wrmsse_weights.parquet` (D-20).

### 2.3 Prevención de fuga de información (tres capas)

1. Cada dato macro entra según su fecha de publicación, con un rezago de 1 mes (`FRED_ALIGN_LAG_MONTHS`, D-02, módulo único `src/data/align.py`).
2. Las variables de ventas separan causalidad de disponibilidad a horizonte: la familia H28 (rezago o ventana con offset 28) es la única utilizable en un pronóstico directo a h = 28 (D-12).
3. La macro lleva un rezago adicional de 2 meses de modelado (`MACRO_MODEL_LAG_MONTHS`, D-15 e H-09), de modo que esté disponible en todo el horizonte.

El filtro de selección macro y el escalador z solo ven train (2011 a 2014), y la selección opera con 48 meses efectivos, no con 59 M de filas (H-07).

## 3. Pipeline de extremo a extremo

Los comandos `make` listados se ejecutan en orden. Las etapas pesadas (M5 completo, TFT, HPO, reconciliación) corren en el servidor universitario (4 × NVIDIA H200, 128 GB de RAM en el contenedor); en local solo se desarrolla y se prueba sobre el subconjunto FOODS_3 (D-05).

| # | Etapa | Módulos (`src/`) | Targets `make` | Artefactos en `results/` (o fuera) |
|---|---|---|---|---|
| 1 | ETL y Feature Store base (M5 a formato largo, FRED a diario sin look-ahead, join, reporte de calidad) | `data/download_m5.py`, `etl_m5.py`, `etl_fred.py`, `align.py`, `schemas.py` (pandera), `build_feature_store.py`, `quality_report.py` | `data`, `etl-all` (`etl-m5`, `etl-fred-daily`, `feature-store`, `quality-report`), `etl-check` | `data_quality_report.html` (no versionado); `data/processed/` (no versionado) |
| 2 | Selección de covariables macro (filtro de información mutua KSG + CCF prewhitened, bootstrap por bloques, prueba de permutación) y escalado z solo con train | `features/macro_selection.py`, `features/scaling.py` | `macro-selection`, `macro-scaler` | `macro_feature_selection.json`, `macro_selection_matrix.csv`, `macro_scaler.json` |
| 3 | Capa gold de features (lags 1, 7, 14, 28, 365; rolling; calendario; banderas; macro) y catálogo | `features/build_features.py`, `temporal.py`, `calendar.py`, `flags.py`, `registry.py`, `catalog.py` | `features`, `features-check`, `feature-catalog` (`features-all` los agrupa) | `data/processed/features_final/` (no versionado), `docs/feature_catalog.md` |
| 4 | Métrica WRMSSE de 12 niveles, ventanas y baselines (SeasonalNaive; LightGBM A/B/C × tweedie y regression) | `evaluation/metrics.py`, `hierarchy.py`, `models/splits.py`, `dataset.py`, `baseline_stats.py`, `baseline_lgbm.py`, `run_baselines.py`, `evaluation/tracking.py` (MLflow) | `wrmsse-weights`, `baselines` (6 corridas), `baselines-check`, `baselines-all` | `wrmsse_weights.parquet`, `baseline_results.csv`, `baseline_metrics.json` |
| 5 | SHAP del LightGBM B (RQ3) y bootstrap pareado de LightGBM (D-25) | `baseline_lgbm.py --config B --shap-only`, `evaluation/bootstrap.py` | `shap-analysis`, `bootstrap-lgbm` | `shap_baseline_lgbm.csv`, `bootstrap_lgbm_val.json` |
| 6 | HPO del TFT con Optuna (TPE + MedianPruner; FOODS_3, solo Config. A; 4 hiperparámetros) | `models/tune_tft.py`, `models/tft_data.py` | `tft-tune`, `tft-tune-summary` | `tuning/tft_best_params.json`, `tuning/tft_trials.csv`, `tuning/tft_tune_log_excerpt.txt` |
| 7 | TFT A y B × 3 semillas en validación, ensambles, gate y bootstrap (`neuralforecast`, D-26) | `models/tft.py`, `models/run_dl.py` | `tft`, `tft-serial`, `tft-gate`, `tft-check` | `dl_results.csv`, `tft_gate_val.json`, `bootstrap_tft_val.json`, `tft_val_log_excerpt.txt` |
| 8 | **Prueba 2016, evaluación única** (TFT A/B × 3 semillas, LightGBM, SeasonalNaive) y bootstrap de H₁ | `models/tft.py`, `run_test_baselines.py`, `run_dl.py` | `tft-test`, `tft-test-check` | `test_results.csv` (centinela), `baseline_results_test.csv`, `bootstrap_tft_test.json`, `bootstrap_lgbm_test.json` |
| 9 | Diagnóstico del desplazamiento macro y del sesgo por nivel (solo lectura; sin target `make`) | `evaluation/macro_shift.py` (`python -m src.evaluation.macro_shift`) | sin target | `macro_shift_summary.json`, `macro_shift_ranges.csv`, `macro_shift_bias.csv` |
| 10 | Reconciliación jerárquica (D-30): bases AutoETS en L1 a L11; Base, BU, TD, TD_avg, MinT-OLS, MinT-WLS; 4 modelos × 6 estrategias | `reconciliation/base_ets.py`, `hierarchical_reconciliation.py` | `reconcile-ets`, `reconcile`, `reconcile-ets-test`, `reconcile-test`, `reconcile-check`, `reconcile-dev` | `reconciliation_val.csv`, `reconciliation_test.csv` (centinela), `bootstrap_reconciliation_{val,test}.json`, `figures/reconciliation_heatmap_{val,test}.png` |
| 11 | Sensibilidad H-25: repredecir los 12 TFT guardados con `input_size = 168`, sin reentrenar | `models/tft_repredict.py` | `tft-h25`, `tft-h25-test` | `h25_sensitivity_val.csv`, `h25_sensitivity_test.csv` (centinela), `h25_bootstrap_{val,test}.json` |

Hiperparámetros del TFT congelados para A y B (`results/tuning/tft_best_params.json`, estudio `tft_A_dev`, trial 34): `hidden_size` = 128, `learning_rate` = 5,59e-4 (0,000559), `dropout` = 0,0421, `input_size` = 168; `val_loss` = 13,2123. El estudio tuvo 35 trials (21 completos, 14 podados), 1.500 pasos como máximo por trial, sobre FOODS_3 y Config. A. En el M5 completo cada run usa hasta 3.000 pasos con parada temprana (paciencia 3, validación cada 200 pasos, D-27).

Soporte transversal: `src/config.py` (rutas, constantes y semillas; `RANDOM_SEED` = 42), `tests/` (suite pytest), `scripts/server/` (setup, pipeline, TFT, HPO, reconciliación, H-25, empaquetado) y `scripts/import_results.sh`.

Verificado por el orquestador: 696 tests pasan, cobertura del 83 % (umbral exigido 80 %) y `flake8` sin avisos.

## 4. Notebooks 00 a 08

Los notebooks son de documentación (D-29): 04, 05, 06 y 07 son autocontenidos sobre FOODS_3 (8.230 series) y sus cifras son de ensayo, no oficiales; las oficiales están en `results/` y en 04b y 08.

| Notebook | Propósito | Qué lee | Hallazgo principal |
|---|---|---|---|
| `00_eda_initial` | EDA inicial del M5 (estructura, jerarquía, ceros, calidad, estacionalidad, eventos, SNAP, precios) | CSV crudos del M5 | 78,4 % de las series con más de la mitad de sus días en cero; componente anual clara (STL); SNAP aumenta ventas (CA +8,5 %, TX +9,8 %, WI +10,1 %) |
| `01_etl_pipeline` | Prototipo celda a celda del ETL de S1, luego estandarizado en `src/data/` | CSV crudos de M5 y FRED, solo constantes de `config.py` | El pipeline de contratos, ETL, alineación anti look-ahead y Feature Store se reproduce y coincide con los artefactos oficiales; las ventas públicas terminan en 2016-05-22 (H-01) |
| `02_eda_macro_correlation` | Selección macro por información mutua y CCF (Config. C) y diagnóstico de series | `macro_feature_selection.json`, `macro_selection_matrix.csv`, agregaciones perezosas del feature store | Solo 2 de 10 indicadores esperados para la Config. C superan el criterio conjunto (déficit, H-08); series no estacionarias |
| `03_feature_engineering` | Verificación visual del catálogo de features sobre 3 series reales | `features_final` (perezoso) y `docs/feature_catalog.md` | La ventana de `sales_roll_mean_28` termina en t-1 (regla causal); calentamiento medido igual al declarado; z-score solo con train |
| `04_baseline_experiments` | Todo S3 (ETL, macro, features, selección tipo filtro, WRMSSE, SeasonalNaive, LightGBM A/B/C, gate, bootstrap, prueba) en FOODS_3 | CSV crudos (FOODS_3), sin importar `src/` | En dev el gate cumplía: B 6,1 % mejor que A, C 8,3 % mejor (el "insight inicial") |
| `04b_baseline_full_results` | Contrasta el ensayo en dev con el M5 completo; no reentrena | `results/baseline_results*.csv`, `baseline_metrics*.json`, `shap_baseline_lgbm.csv`, `bootstrap_lgbm_*.json`, `wrmsse_weights.parquet` | En el M5 completo el gate NO cumple (B +1,60 % con tweedie): el efecto de dev no generalizó (H-16); SHAP macro 3,2 % |
| `05_dl_experiments` | TFT A vs B sobre FOODS_3: dataset Nixtla, mini-HPO, 3 semillas, gate, prueba | CSV crudos (FOODS_3); GPU para el perfil completo, humo en CPU | El daño de la macro al TFT se reproduce en dev: B peor en validación (+26,6 %) y en prueba (+3,3 %), concentrado en L1 a L9 (H-26) |
| `06_macro_shift_diagnostic` | Diagnóstico del desplazamiento macro y del sesgo por nivel (H-24) en FOODS_3 | CSV crudos (FOODS_3) | Reproduce el patrón del run completo: columnas macro fuera del rango de train; el sesgo de nivel explica solo parcialmente el daño |
| `07_reconciliation` | Diseño preregistrado D-30 sobre FOODS_3: matriz sumadora, bases AutoETS, 6 estrategias | Pronósticos dev de 04 y 05 | BU reproduce 04 y 05 (|Δ| máx. 4,9e-07); en validación el signo frente a BU coincide con el full en 19 de 20 combinaciones y en prueba en 10 de 20 |
| `08_final_results` | Anexo de resultados oficiales del M5 completo (tabla maestra, H₁, niveles, LightGBM, robustez, desplazamiento, reconciliación, indicadores) | Solo `results/` (CSV y JSON); no entrena ni importa `src/` | Los resultados oficiales de las secciones 7 y 8 de este documento; corre en segundos en local |

## 5. Decisiones D-01 a D-32

| Id | Título | Resumen |
|---|---|---|
| D-01 | Capa base del Feature Store sin features derivados | Se separan dos capas: la base (M5 + macro alineada, S1) y la gold con lags, rolling y calendario (S2) |
| D-02 | Regla anti look-ahead en un único módulo | Toda la alineación temporal de series de baja frecuencia vive en `src/data/align.py`; mitiga R07 |
| D-03 | Limitación del rezago de 1 mes | El rezago supone publicación el día 1 del mes siguiente; algunas series se publican a mitad de mes, así que el criterio es algo optimista |
| D-04 | Catálogo FRED: 20 series, no 50 | Se mantienen 8 núcleo + 12 extendidas basadas en FRED-MD |
| D-05 | Subconjunto de desarrollo FOODS_3 | 823 ítems × 10 tiendas (8.230 series, 15,9 M de filas) para iterar rápido; activa el plan B de R06 |
| D-06 | Procesamiento tienda por tienda | El ETL y el feature store procesan una tienda a la vez, con memoria acotada y más rápido que el streaming global |
| D-07 | Particionado `year=YYYY/store_id=XX` con columnas duplicadas | `year` y `store_id` se conservan dentro del Parquet y se lee sin hive partitioning para mantener los tipos del contrato |
| D-08 | La cobertura no se logra excluyendo módulos | Se testearon con mocks `download_m5` y `etl_fred`; la cobertura honesta es 83 %, no 84 % con exclusiones |
| D-09 | Una sola fuente de configuración de linting | `.flake8` es la única fuente; se fijan versiones exactas de black, isort y flake8 |
| D-10 | `expect_full` separa qué construir de qué exigir | Parámetro explícito para exigir el conteo exacto del M5 (59.181.090 filas) solo en el pipeline real |
| D-11 | `features_final/` particionado | Se evita un Parquet único de unos 2,5 GB; se reutiliza el particionado por año y tienda |
| D-12 | Familias H1/H28 | Se distingue causalidad (offset ≥ 1) de disponibilidad a horizonte h = 28 (offset 28); solo H28 es válida en un pronóstico directo |
| D-13 | `is_active` sin imputar | El 20,78 % de `sell_price` nulo son filas previas al alta del ítem; se marca con una bandera y se entrena solo con `is_active = 1` |
| D-14 | Ventana canónica única d ≥ 366 | Todos los modelos comparten el origen de entrenamiento para no confundir modelo con tamaño del train |
| D-15 | Rezago macro de modelado de 2 meses | Implementa H-09; hace la macro disponible en todo el horizonte sin fuga, a costa de ~1 mes de información |
| D-16 | `MODEL_TRAIN_START_EFFECTIVE = 2012-02-01` | Máximo entre el calentamiento de `lag_365` y el de `_yoy` con rezago de 2 meses, igual para A, B y C |
| D-17 | `is_active` filtra solo en entrenamiento | En evaluación se usan todas las series-día para que el WRMSSE sea comparable entre modelos |
| D-18 | statsforecast en vez de statsmodels | Permite baselines estadísticos para las 30.490 series; catálogo inicial de 7 modelos (luego reducido en D-23) |
| D-19 | Hiperparámetros idénticos en A, B y C | Aísla el efecto de las covariables; la arquitectura base se mantiene constante y lo hace ejecutable un assert |
| D-20 | Definición operativa del WRMSSE | Escala desde la primera venta no nula; pesos en dólares de los últimos 28 días de train; 12 niveles con peso 1/12; scopes `validation` y `test` persistidos |
| D-21 | S3 no toca el test | La prueba 2016 queda sellada hasta la evaluación final; usarla exige un flag explícito y emite aviso |
| D-22 | Retiro del US Census Bureau (MARTS) | Tras corregir bugs, las 3 series Census no aportaron señal que FRED no tuviera; resultado negativo documentado |
| D-23 | Reducción de modelos | S3 queda en SeasonalNaive + LightGBM y S4 en TFT A vs B; se retiran AutoETS/AutoARIMA/Naive/Croston/TSB/ADIDA, DeepAR y N-HiTS |
| D-24 | Tratamiento del gate NO CUMPLE de S3 | El resultado negativo no bloquea S4 (R04); no se redefine la Config. B a posteriori |
| D-25 | Diseño del bootstrap pareado | Remuestreo estratificado por nivel de las contribuciones w·RMSSE, mismos índices para ambos modelos, B = 1.000, IC por percentiles, p unilateral |
| D-26 | Arranque de S4 (TFT) | `neuralforecast`; Optuna en FOODS_3 solo con Config. A y valores congelados para B; 3 semillas; macro como `futr_exog` con rezago de 2 meses |
| D-27 | Ajustes de coste del TFT | Lotes de inferencia mayores, TF32, `val_check_steps` = 200 y paciencia 3, tras el benchmark de H-20 |
| D-28 | Implementación de la Fase 5 | Colas por GPU, gate, reajuste hasta 2015-12-31 para la prueba y centinela `test_results.csv` |
| D-29 | Política de notebooks | Notebooks de documentación; 04 a 07 autocontenidos sobre FOODS_3 y con salidas guardadas |
| D-30 | Diseño preregistrado de S5 | Bases AutoETS comunes en L1 a L11, 4 modelos × 6 estrategias, regla de selección por validación y prueba única con centinela |
| D-31 | Cierre de H-25 | Corrección de `predict_windows` en `src/` (solo corridas futuras) y sensibilidad en prueba preregistrada con centinela propio |
| D-32 | Retiro de la API REST (S6), RQ2 y H₂ | Decisión por calendario, aceptada por el director el 2026-10-13; "end-to-end" pasa a significar datos a reconciliación |

## 6. Hallazgos H-01 a H-28

Estado: **confirmado** = hallazgo verificado y vigente; **refutado** = el hallazgo refuta una hipótesis (de la disertación o de trabajo); **histórico** = defecto o contingencia ya resuelto, conservado como trazabilidad.

| Id | Título | Resumen | Estado |
|---|---|---|---|
| H-01 | El test pierde 28 días | Las ventas públicas terminan el 2016-05-22; el test efectivo es de 143 días calendario (5 ventanas, 140 días evaluados) | histórico |
| H-02 | La API del Census exige clave | Sin clave responde HTTP 200 con una página HTML, no un error | histórico |
| H-03 | Caché ciego truncaba el catálogo | Pedir 20 series sobre un caché de 8 devolvía 8 columnas sin avisar; corregido | histórico |
| H-04 | `verify_fred_integrity` insatisfacible | Exigía un índice a 2016-12-31 que una serie mensual nunca alcanza | histórico |
| H-05 | Bug en `etl_census.py` | `time` dentro del parámetro `get` bloqueaba la API con HTTP 400; corregido | histórico |
| H-06 | Subset dev ausente en disco | Estaba documentado en D-05 pero no existía; se construyó | histórico |
| H-07 | n efectivo de la selección macro = 48 meses | La macro es nacional y mensual: calcular MI contra 43,7 M de filas sería pseudo-replicación | confirmado |
| H-08 | Config. C obtiene 2 de 10 covariables | Solo TOTALSL y UNRATE superan el criterio conjunto; 7 indicadores con MI nula | confirmado |
| H-09 | Macro no disponible en el origen a h = 28 | El rezago de 1 mes es causal pero insuficiente para un pronóstico directo; se añade rezago de 2 meses (D-15) | confirmado |
| H-10 | Columnas Census fantasma en la Config. B | El nombre real (`census_marts_*`) dejaba la fuente fuera de B; corregido, luego Census retirado (D-22) | histórico |
| H-11 | `is_active` no es el denominador del WRMSSE | La escala oficial arranca en la primera venta, no en el primer precio; corregido (D-20) | histórico |
| H-12 | Desbordamiento de Int16 en la escala del RMSSE | Producía escalas negativas; se corrige con cast a Float64 | histórico |
| H-13 | mlflow 3.15.1 rechaza el backend de ficheros | Requiere `MLFLOW_ALLOW_FILE_STORE=true` | histórico |
| H-14 | `baselines-all` entrenaba dos veces y el SHAP iba sobre la Config. A | Se corrigen el Makefile y el SHAP sobre la Config. B, la única con macro completa | histórico |
| H-15 | La parada temprana de LightGBM usa las ventanas de validación reportadas | El WRMSSE de validación es algo optimista, por igual en todas las configuraciones; limitación vigente | confirmado |
| H-16 | El gate de S3 no generaliza de dev a full | En el M5 completo B es +1,60 % peor que A con tweedie (en dev era −6,1 %); la macro daña sobre todo los niveles agregados | refutado |
| H-17 | Presupuesto de cómputo de S3 sobreestimado | El bloque baseline completo tardó unos 20 min, no horas | histórico |
| H-18 | Pronósticos por serie fuera del tarball; dev y full comparten nombre | Se separan los directorios y se documenta el empaquetado | histórico |
| H-19 | `shap-analysis` sobrescribía B/tweedie con un reentrenamiento no idéntico | Explica 0,6644 frente a 0,6657 (ver 7.2); corregido con `--shap-only` y `deterministic=True` | confirmado |
| H-20 | Benchmark del TFT en la H200 | La validación, no el entrenamiento, domina el coste (~64 s por validación, 67 % del fit) | confirmado |
| H-21 | HPO del TFT: el ganador cae en el borde del espacio | `input_size` es el único hiperparámetro relevante (fANOVA 0,70); ganador 128 / 5,59e-4 / 0,042 / 168 | confirmado |
| H-22 | [GATE CRÍTICO] de S4 NO CUMPLE | En validación la macro empeora el TFT un 27,5 % (0,7362 frente a 0,9391) | refutado |
| H-23 | Prueba de H₁ en test 2016 | H₁ se rechaza: B +24,4 % peor, IC95 % [+0,156; +0,190] | refutado |
| H-24 | Diagnóstico del mecanismo de H-22 | El desplazamiento macro es masivo (27 y 24 de 40 columnas fuera de rango), pero el sesgo de nivel explica el daño solo en parte en validación y no en prueba | refutado |
| H-25 | El TFT predijo con 112 días aunque usa `input_size` = 168 | La librería rellena con ceros 56 días sin avisar; confirmado en código y logs de los commits `facc77c` y `cd4253d` | confirmado |
| H-26 | Notebooks autocontenidos en FOODS_3 | El daño de la macro al TFT se reproduce (val +26,6 %, test +3,3 %); LightGBM no generaliza ni dentro de dev | confirmado |
| H-27 | Reconciliación (S5) | BU gana en tres de los cuatro modelos; la reconciliación anula la brecha A/B del TFT sustituyendo sus agregados, no corrigiéndolos | confirmado |
| H-28 | Sensibilidad H-25 | Con 168 días la brecha A/B baja de +27,5 % a +11,2 % (val) y de +24,4 % a +6,3 % (test); B sigue siendo peor | confirmado |

## 7. Resultados finales oficiales

Todas las cifras son WRMSSE de 12 niveles (menor es mejor), salvo indicación. Las cifras de prueba cubren 5 ventanas de 2016 (140 días evaluados); las de validación, 13 ventanas de 2015. Los TFT son ensambles (media) de 3 semillas.

### 7.1 Prueba 2016 (`results/test_results.csv`)

| Modelo | Config. | Objetivo | Semilla | WRMSSE | L1 | L12 |
|---|---|---|---|---:|---:|---:|
| TFT | A | MSE | ensamble | **0,7068** | 0,5450 | 0,8436 |
| TFT | A | MSE | 1 / 2 / 3 | 0,7442 / 0,7945 / 0,7117 | 0,5952 / 0,7162 / 0,5345 | 0,8473 / 0,8456 / 0,8468 |
| TFT | B | MSE | ensamble | 0,8793 | 0,8118 | 0,8536 |
| TFT | B | MSE | 1 / 2 / 3 | 1,2355 / 0,8572 / 0,8913 | 1,3863 / 0,7609 / 0,8304 | 0,8691 / 0,8547 / 0,8558 |
| LightGBM | A | tweedie | n/a | **0,6461** | 0,4389 | 0,8615 |
| LightGBM | A | regression | n/a | 0,6476 | 0,4245 | 0,8638 |
| LightGBM | B | tweedie | n/a | 0,6744 | 0,4950 | 0,8641 |
| LightGBM | B | regression | n/a | 0,6638 | 0,4533 | 0,8645 |
| SeasonalNaive | n/a | n/a | n/a | 0,9845 | 0,8159 | 1,1319 |

El mejor modelo es LightGBM A con tweedie. Todos superan a SeasonalNaive. El TFT A queda un 9,4 % por encima de LightGBM A. La desviación típica entre semillas en prueba es 0,042 (A) y 0,209 (B, dominada por la semilla 1 con 1,2355). En cada par de semillas, A < B.

### 7.2 Validación 2015

| Modelo | Config. | Objetivo | WRMSSE | L1 | L12 |
|---|---|---|---:|---:|---:|
| SeasonalNaive | n/a | n/a | 1,0190 | 0,8900 | 1,0720 |
| LightGBM | A | tweedie | **0,6539** | 0,3963 | 0,8264 |
| LightGBM | B | tweedie | 0,6644 | 0,4289 | 0,8253 |
| LightGBM | C | tweedie | 0,6698 | 0,4262 | 0,8283 |
| LightGBM | A | regression | 0,6881 | 0,4422 | 0,8274 |
| LightGBM | B | regression | 0,6808 | 0,4211 | 0,8301 |
| TFT ensamble | A | MSE | 0,7362 (semillas 0,8587 / 0,7068 / 0,7474) | 0,5793 | 0,8068 |
| TFT ensamble | B | MSE | 0,9391 (semillas 1,1254 / 1,0212 / 0,9612) | 0,9099 | 0,8161 |

Desviación entre semillas en validación: 0,0786 (A) y 0,0831 (B) (`tft_gate_val.json`). Las columnas de nivel de LightGBM son las de `wrmsse_l1` y `wrmsse_l12` de `baseline_results.csv`.

**Por qué LightGBM B/tweedie vale 0,6644 y 0,6657.** `baseline_results.csv` registra 0,6644 (0,664427), el resultado de la corrida oficial de baselines. Después, `make shap-analysis` (en su versión anterior, `--shap --force`) reentrenó B/tweedie con la misma configuración y semilla, pero LightGBM multihilo sin `deterministic=True` no reproduce bit a bit, y sobrescribió el parquet de pronósticos y el booster con un modelo que da 0,6657 (0,665709). Esa es la versión que leen el bootstrap y la reconciliación (los parquets de pronósticos), y por eso el bootstrap de validación declara `csv_wrmsse_mismatch: {"b": 0.6644}`. La diferencia (0,0013, 0,19 %) es variabilidad de entrenamiento, un orden de magnitud menor que la brecha A a B. La corrida de validación de LightGBM se mantiene oficial en 0,6644; en las tablas de reconciliación y en el bootstrap de validación aparece 0,6657. En prueba no hay discrepancia (0,6744). H-19 corrigió el flujo (`--shap-only`, `deterministic=True`); un nuevo run no reproducirá el CSV bit a bit.

### 7.3 Contrastes bootstrap pareados (1.000 réplicas, semilla 42)

Δ = WRMSSE(B o C) − WRMSSE(A); positivo significa que la configuración con macro es peor. El IC95 % es por percentiles; el p-valor es unilateral para H₁ (Δ < 0): un p cercano a 1 indica que B no mejora a A. El campo `significant` de los JSON se refiere a H₁ (Δ < 0 con p < 0,05), por lo que es `false` también cuando B es significativamente peor. Aquí un contraste se declara significativo cuando el IC95 % no contiene el cero.

| Contraste | Partición | WRMSSE A | WRMSSE B | Δ | Δ % | IC95 % de Δ | p (H₁) | d_z |
|---|---|---:|---:|---:|---:|---|---:|---:|
| TFT A vs B (H₁) | Prueba | 0,7068 | 0,8793 | +0,1725 | +24,4 | [+0,1558; +0,1900] | 1,000 | 0,41 |
| TFT A vs B (gate) | Validación | 0,7362 | 0,9391 | +0,2028 | +27,5 | [+0,1731; +0,2327] | 1,000 | 0,35 |
| LightGBM tweedie A vs B | Prueba | 0,6461 | 0,6744 | +0,0283 | +4,4 | [+0,0216; +0,0360] | 1,000 | 0,04 |
| LightGBM tweedie A vs B | Validación | 0,6539 | 0,6657 | +0,0118 | +1,8 | [−0,0028; +0,0254] | 0,950 | −0,06 |
| LightGBM regression A vs B | Prueba | 0,6476 | 0,6638 | +0,0162 | +2,5 | [+0,0115; +0,0211] | 1,000 | 0,02 |
| LightGBM regression A vs B | Validación | 0,6881 | 0,6808 | −0,0072 | −1,0 | [−0,0181; +0,0035] | 0,102 | −0,03 |
| LightGBM tweedie A vs C | Validación | 0,6539 | 0,6698 | +0,0158 | +2,4 | [+0,0009; +0,0302] | 0,979 | −0,02 |
| TFT A vs B, repredicho con 168 días (H-25) | Prueba | 0,6567 | 0,6983 | +0,0416 | +6,3 | [+0,0364; +0,0470] | 1,000 | 0,23 |
| TFT A vs B, repredicho con 168 días (H-25) | Validación | 0,7298 | 0,8117 | +0,0819 | +11,2 | [+0,0688; +0,0949] | 1,000 | 0,17 |

El +1,8 % de LightGBM tweedie en validación usa el run reentrenado de B (0,6657); con la fila de `baseline_results.csv` (0,6644) sería +1,6 %. Los contrastes de LightGBM en prueba son un análisis secundario no preregistrado. El bootstrap remuestrea series estratificado por nivel sobre las contribuciones `w_i · RMSSE_i` de las ventanas apiladas, y trata como independientes las series de cada nivel; los intervalos son, por tanto, algo optimistas.

**Distribución por nivel (prueba).** Con los pronósticos oficiales, el TFT B es entre un 21,3 % y un 49,0 % peor que el A en los niveles L1 a L9 y un 4,2 %, 2,3 % y 1,2 % peor en L10, L11 y L12. LightGBM tweedie reproduce el perfil a menor escala (+12,8 % en L1; +0,3 % en L12). Con el repredicho de 168 días, la brecha del TFT por nivel baja y sigue concentrada en los agregados.

### 7.4 Reconciliación jerárquica (D-30; WRMSSE de 12 niveles)

Bases de L1 a L11: AutoETS (`season_length` = 7), comunes a A y B y sin macro. Pronósticos de la hoja: los oficiales de cada modelo. BU reproduce exactamente los WRMSSE oficiales (aserción < 1e-9).

| Modelo | Partición | Base | BU | TD | TD_avg | MinT-OLS | MinT-WLS |
|---|---|---:|---:|---:|---:|---:|---:|
| LightGBM A tweedie | Validación | 0,8507 | **0,6539** | 0,8575 | 0,9360 | 0,8404 | 0,7974 |
| LightGBM B tweedie | Validación | 0,8507 | **0,6657** | 0,8566 | 0,9360 | 0,8419 | 0,8015 |
| TFT A | Validación | 0,8491 | **0,7362** | 0,8482 | 0,9360 | 0,8406 | 0,8112 |
| TFT B | Validación | 0,8499 | 0,9391 | 0,8483 | 0,9360 | 0,8431 | **0,8187** |
| LightGBM A tweedie | Prueba | 0,7841 | **0,6461** | 0,7810 | 0,8138 | 0,7717 | 0,7402 |
| LightGBM B tweedie | Prueba | 0,7844 | **0,6744** | 0,7815 | 0,8138 | 0,7725 | 0,7433 |
| TFT A | Prueba | 0,7826 | **0,7068** | 0,7743 | 0,8138 | 0,7730 | 0,7445 |
| TFT B | Prueba | 0,7835 | 0,8793 | 0,7755 | 0,8138 | 0,7740 | **0,7507** |

(En negrita, la mejor estrategia de cada modelo; la regla de selección fijada es la de menor WRMSSE de validación, y la prueba confirma la misma elección.) TD_avg da el mismo resultado con los cuatro modelos porque sus proporciones no dependen del modelo de la hoja; su contraste A frente a B es degenerado.

- Frente a BU, ninguna estrategia mejora a LightGBM A, LightGBM B ni TFT A: todas empeoran con IC95 % enteramente positivo en ambas particiones (de +5,3 % para TFT A con MinT-WLS en prueba, a +43,1 % para LightGBM A con TD_avg en validación). Causa: las bases agregadas AutoETS son peores que la suma de la hoja (por ejemplo, L1 de LightGBM A en prueba: 0,588 con AutoETS frente a 0,439 con BU). MinT-WLS empeora los niveles L1 a L9 pero mejora L10 a L12.
- TFT B es el único caso en que reconciliar ayuda: MinT-WLS lo mejora un 12,8 % en validación (IC95 % [−0,146; −0,095]) y un 14,6 % en prueba (IC95 % [−0,153; −0,101]); la razón es que su BU es malo justo en los agregados.
- Brecha A/B (B − A) bajo cada estrategia, en %: TFT validación Base +0,09, BU +27,55, TD +0,02, MinT-OLS +0,29, MinT-WLS +0,93; TFT prueba Base +0,11, BU +24,41, TD +0,16, MinT-OLS +0,12, MinT-WLS +0,83; LightGBM validación BU +1,80 y MinT-WLS +0,51; LightGBM prueba BU +4,39 y MinT-WLS +0,42. Con bases agregadas comunes la brecha cae por debajo del 1 %, pero sigue siendo positiva y significativa con MinT-OLS y MinT-WLS. Eligiendo la mejor estrategia de cada brazo, TFT B reconciliado (MinT-WLS, 0,7507) queda un 6,2 % peor que TFT A con BU (0,7068) en prueba, y +11,2 % en validación; estas dos últimas cifras son descriptivas (sin bootstrap preregistrado).
- Lectura: la reconciliación no corrige el efecto de la macro; lo neutraliza al reemplazar los agregados de los dos brazos por los mismos. El veredicto de H₁ no cambia.

### 7.5 Sensibilidad H-25 (repredicción con `input_size` = 168, sin reentrenar)

Los 12 TFT guardados (A y B × 3 semillas × validación y prueba) se repredijeron con la ventana de entrada de 168 días con la que se entrenaron, en vez de 112. La lectura se fijó antes de correr (D-31): si el IC95 % de B − A seguía enteramente positivo, el rechazo de H₁ se declararía robusto al defecto, y el resultado oficial seguiría siendo el registrado.

| Config. | Semilla | Val. oficial (112) | Val. repredicho (168) | Prueba oficial (112) | Prueba repredicho (168) |
|---|---|---:|---:|---:|---:|
| A | 1 | 0,8587 | 0,8323 | 0,7442 | 0,6878 |
| A | 2 | 0,7068 | 0,7044 | 0,7945 | 0,7409 |
| A | 3 | 0,7474 | 0,7361 | 0,7117 | 0,6994 |
| A | ensamble | 0,7362 | 0,7298 | 0,7068 | 0,6567 |
| B | 1 | 1,1254 | 0,9623 | 1,2355 | 0,7311 |
| B | 2 | 1,0212 | 0,7940 | 0,8572 | 0,8040 |
| B | 3 | 0,9612 | 0,8721 | 0,8913 | 0,8186 |
| B | ensamble | 0,9391 | 0,8117 | 0,8793 | 0,6983 |
| Brecha B − A (ensamble) | | +27,5 % | +11,2 % | +24,4 % | +6,3 % |

El defecto perjudicaba mucho más a B: al corregirlo, B baja un 13,6 % en validación y un 20,6 % en prueba, y A solo un 0,9 % y un 7,1 %. Explica cerca del 60 % de la brecha de validación y el 76 % de la de prueba. En prueba, ninguna serie tiene menos de 168 días de historia, así que el relleno se elimina por completo. Conclusión: el rechazo de H₁ es robusto al defecto; su magnitud no lo es. El +24,4 % es el resultado registrado y el +6,3 % es la estimación más fiel del efecto sobre un TFT bien configurado. El TFT A corregido (0,6567) queda a un 1,6 % de LightGBM A (observación descriptiva).

### 7.6 Desplazamiento de la distribución macro (H-24, `results/macro_shift_summary.json`)

Se miden las 40 columnas macro tal como las ve el modelo (con rezago de 2 meses), con el rango de train 2012-02-01 a 2014-12-31.

| Indicador | Validación 2015 | Prueba 2016 |
|---|---:|---:|
| Columnas con algún día fuera del rango de train | 27 de 40 | 24 de 40 |
| Columnas con la mayoría de los días fuera | 20 | 23 |
| Columnas con \|z medio\| > 1 | 29 | 27 |

El caso más extremo es el índice del dólar (`fred_DTWEXBGS_z`): la media de la columna en el periodo está a 8,2 desviaciones típicas de train en validación y a **12,6** (12,5774) en prueba, siempre por encima del máximo de train. Le siguen el petróleo (`fred_DCOILWTICO_z`, −9,5 en prueba) y la variación interanual de la producción industrial (`fred_INDPRO_yoy`, −8,2 en prueba). El z se calcula como (media del periodo − media de train) / desviación típica de train.

Sesgo relativo global (pronóstico − real)/real y parte del MSE de L1 debida al sesgo (sesgo²/MSE):

| Modelo | Sesgo val. | Sesgo prueba | Sesgo²/MSE L1 val. | Sesgo²/MSE L1 prueba |
|---|---:|---:|---:|---:|
| TFT A (ensamble) | −3,7 % | −5,0 % | 0,18 | 0,43 |
| TFT B (ensamble) | −7,8 % | −1,1 % | 0,32 | 0,01 |
| LightGBM A tweedie | +1,9 % | −3,3 % | 0,10 | 0,29 |
| LightGBM B tweedie | −2,4 % | −4,5 % | 0,14 | 0,42 |

La hipótesis de un sesgo de nivel común solo se apoya en parte: en validación B subestima el doble que A, pero en prueba B sesga menos que A (−1,1 % frente a −5,0 %) y es un 24,4 % peor. El desplazamiento está bien documentado; **el mecanismo exacto del daño queda abierto**. Los candidatos son la extrapolación de la red fuera de rango, la varianza entre semillas y el relleno de la ventana de inferencia (H-25).

### 7.7 Indicadores: información mutua y SHAP (RQ3)

- **Filtro de información mutua** (`macro_feature_selection.json`; estimador KSG con 3 vecinos, n efectivo 48 meses, prueba de permutación por bloques de 12 meses con 400 permutaciones y α = 0,05): solo 2 de los 20 indicadores superan el filtro, `TOTALSL` (crédito al consumo; MI 0,777, p = 0,010, frecuencia de selección 0,99) y `UNRATE` (desempleo; MI 0,467, p = 0,045, frecuencia 0,90). Siete indicadores tienen MI estimada nula. Ninguno de los dos sobrevive a una corrección de Bonferroni por 20 contrastes (α/20 = 0,0025). La Config. C (solo `TOTALSL` y `UNRATE`) obtuvo 2 de los 10 indicadores nominales (H-08) y es un 2,4 % peor que A en validación (0,6698 frente a 0,6539).
- **SHAP de LightGBM B/tweedie** (`shap_baseline_lgbm.csv`, 76 variables, columna `mean_abs_shap`, medio sobre las filas explicadas). Las cinco principales son:

| Rango | Variable | \|SHAP\| medio |
|---:|---|---:|
| 1 | `sales_roll_mean_28_h28` | 0,5052 |
| 2 | `item_id` | 0,1854 |
| 3 | `dept_id` | 0,1371 |
| 4 | `sales_roll_std_28_h28` | 0,1364 |
| 5 | `sales_roll_mean_14_h28` | 0,1230 |

Estas cinco suman el 65 % de la importancia total. **Peso agregado de la macro (3,2 %):** es la suma de `mean_abs_shap` de las 40 columnas `fred_*` (0,0537) dividida por la suma de `mean_abs_shap` de las 76 variables (1,6732), es decir 3,21 %. La primera columna macro es `fred_TOTALSL_yoy`, en el puesto 21 de 76 (0,0075); le sigue `fred_M2SL_yoy` (puesto 23, 0,0068). La masa monetaria (M2SL), que no superó el filtro, es la segunda macro para el modelo; el desempleo, segundo seleccionado por el filtro, queda en el puesto 44. Las dos medidas solo coinciden en `TOTALSL`.

## 8. Conclusiones y limitaciones

### 8.1 Conclusiones (alineadas con `06_conclusions.tex`)

1. **La macro no mejora el pronóstico: lo empeora.** En prueba, el TFT con macro es un 24,4 % peor que sin ella (0,8793 frente a 0,7068; IC95 % [+0,156; +0,190]) y H₁ se rechaza. Corregido el desajuste de la ventana de inferencia, la brecha baja a +6,3 % ([+0,036; +0,047]) y sigue siendo significativa: el rechazo es robusto, la magnitud no. LightGBM reproduce el signo con un efecto menor (+4,4 % con tweedie y +2,5 % con L2 en prueba), no significativo en validación.
2. **El daño se concentra en los agregados.** El TFT con macro es entre un 21 % y un 49 % peor en los niveles 1 a 9 y entre un 1,2 % y un 4,2 % en los de producto. Las decisiones que dependen de pronósticos por tienda, estado o total son las más expuestas.
3. **La reconciliación no corrige el efecto.** Bottom-up es la mejor estrategia para tres de los cuatro modelos. MinT-WLS mejora un 14,6 % al TFT con macro, pero este queda un 6,2 % detrás del TFT sin macro; la brecha solo cae por debajo del 1 % cuando ambos brazos comparten las mismas bases agregadas.
4. **Ningún indicador aporta un valor incremental claro.** Solo 2 de 20 superan el filtro de información mutua, ninguno resiste una corrección por comparaciones múltiples, las 40 columnas macro suman el 3,2 % de la importancia SHAP y la Config. C es un 2,4 % peor que A en validación.
5. **Dos riesgos de evaluación pueden cambiar la conclusión.** FOODS_3 invirtió el signo del efecto sobre LightGBM (B −6,1 % frente a +1,6 % en el M5 completo, en validación), y un defecto silencioso en la ventana de inferencia cuadruplicó la brecha del TFT sin alterar su signo. Ninguno se habría detectado sin evaluar sobre los datos completos y sin una reimplementación independiente.

Implicación práctica: para un minorista que pronostica a diario por producto-tienda, incorporar indicadores macro nacionales y mensuales añade coste de mantenimiento y riesgo de error sin una ganancia de precisión medible. Como el diseño da a la macro más información de la que tendría en tiempo real (regla de publicación optimista y última revisión de cada dato), el resultado negativo es previsiblemente conservador.

Trabajo futuro: (1) cerrar el mecanismo (reentrenar el TFT con la ventana correcta y más semillas; ablacionar por separado las columnas en niveles y las interanuales); (2) señales exógenas más cercanas a la demanda (indicadores por estado o de frecuencia semanal, con vintages históricas); (3) reforzar los modelos (pérdidas para demanda intermitente, bases de ML en los nodos agregados); (4) medir el efecto de la brecha agregada sobre inventario y nivel de servicio.

### 8.2 Limitaciones

- **Periodo de prueba corto.** 143 días calendario (140 evaluados en 5 orígenes), porque los últimos 28 días del M5 no son públicos; las cifras no son comparables con la tabla de la competencia, y la brecha ya varió entre validación y prueba.
- **Selección de indicadores.** 48 meses efectivos limitan la potencia; un efecto real pero moderado podría no detectarse.
- **Modelos.** Una sola arquitectura profunda; HPO sobre un subconjunto (FOODS_3) y solo sobre la Config. A, con dos óptimos en el borde del espacio (`hidden_size` 128 e `input_size` 168); el TFT A y el B comparten hiperparámetros, lo que si acaso favorece a A. No hay modelos para demanda intermitente. Dos de los seis modelos TFT de prueba alcanzaron el máximo de 3.000 pasos.
- **Defecto H-25.** Los pronósticos oficiales del TFT se hicieron con 112 días; la corrección se aplicó a `src/` y se cuantificó (sección 7.5) sin reentrenar, por lo que la versión repredicha es de sensibilidad, no oficial. En validación, hasta 1.962 series por ventana (altas tardías) siguen rellenándose.
- **Inferencia estadística.** El bootstrap trata las series de cada nivel como independientes (intervalos optimistas); los niveles L1, L2 y L4 tienen entre 1 y 3 series. Los contrastes de LightGBM, más pequeños, deben leerse con cautela. Los 32 contrastes de reconciliación no están corregidos por multiplicidad.
- **Reconciliación.** Bases agregadas solo AutoETS; `wls_var` y `mint_shrink` excluidos por requisitos de residuos.
- **Validación de LightGBM.** La parada temprana usa las ventanas sobre las que se reporta el WRMSSE de validación (H-15), por lo que es algo optimista, por igual en todas las configuraciones. LightGBM de prueba no reescala el número de árboles por el año adicional.
- **Mecanismo abierto y despliegue.** No se explica el mecanismo exacto del daño y no se evalúa la viabilidad operativa de inferencia en producción (D-32).
- **Diseño favorable a la macro.** Regla de publicación de un mes y última revisión de cada dato (sin vintages): da a B más información de la real.

## 9. Reproducibilidad

### 9.1 Entorno

- Entorno conda `hierarchical-forecasting` (`environment.yml`, Python 3.11.8, versiones fijadas con `==`): `polars` 1.43.2, `scikit-learn` 1.9.0, `lightgbm` 4.7.0, `torch` 2.13.0 (build CPU en local; en el servidor se reinstala con CUDA), `neuralforecast` 3.2.1, `hierarchicalforecast` 1.5.1, `statsforecast` 2.1.1, `optuna` 4.9.0, `mlflow` 3.15.1, `shap` 0.51.0, `pandera` 0.32.1.
- Semilla global 42 (`RANDOM_SEED`); semillas del TFT 1, 2 y 3; bootstrap con 1.000 réplicas y semilla 42. LightGBM usa `deterministic=True` desde H-19.
- Credenciales en `.env` (plantilla `.env.example`): `FRED_API_KEY`, `KAGGLE_USERNAME` y `KAGGLE_KEY`.
- Hardware de referencia: local de 16 núcleos y 31 GB de RAM sin GPU CUDA; servidor con 4 × NVIDIA H200 (141 GB) y 128 GB de RAM. Detalles y tiempos en `docs/SERVER.md`.

### 9.2 Comandos `make` clave

```bash
make setup && conda activate hierarchical-forecasting   # entorno
make check-env && make test && make lint                 # verificación (696 tests, 83 % de cobertura)
make data && make etl-all && make features-all           # datos y features (etapas 1 a 3)
make baselines-all                                       # S3: pesos WRMSSE, 6 baselines, SHAP
make tft-tune                                            # HPO con Optuna (servidor)
make tft && make tft-test                                # TFT en validación y prueba (servidor; prueba una sola vez)
make reconcile && make reconcile-test                    # reconciliación (servidor; prueba una sola vez)
make tft-h25 && make tft-h25-test                        # sensibilidad H-25
make baselines-check                                     # verifica baseline_results.csv en un clon limpio
make figures results-figures methods-figures             # figuras
jupyter nbconvert --to notebook --execute --inplace notebooks/08_final_results.ipynb   # tablas oficiales sin reentrenar
```

Los tiempos medidos en el servidor incluyen: baselines completos ≈ 20 min; reconciliación en validación 2.677 s (1.785 s de AutoETS) y en prueba 1.213 s. `make tft-check`, `tft-test-check` y `reconcile-check` requieren los modelos y pronósticos por serie, que no están versionados (se obtienen con `make import-results TARBALL=...` desde el tarball del servidor). Para reproducir bit a bit los pronósticos oficiales del TFT hay que usar los commits `facc77c` (validación) y `cd4253d` (prueba), previos a la corrección de `predict_windows`; la validación de la reconciliación y de H-25 se corrió en `37c90cb` y la sensibilidad en prueba en `9759b0b`.

**Aviso sobre los centinelas.** `make tft-test`, `make reconcile-test` y `make tft-h25-test` se niegan a correr si ya existen `results/test_results.csv`, `results/reconciliation_test.csv` y `results/h25_sensitivity_test.csv`. Los resultados reportados salen de una única evaluación y no deben repetirse; `FORCE=1` existe solo para repetirlos deliberadamente.

### 9.3 Qué está versionado y qué no

| Versionado en git | No versionado (`.gitignore` o fuera del repo) |
|---|---|
| `src/`, `tests/`, `scripts/`, `Makefile`, `environment.yml`, `pyproject.toml`, `LICENSE` (MIT, código) | `data/` (crudos y procesados: M5, FRED, `features_final/`, pronósticos por serie) |
| `notebooks/00` a `08` con salidas guardadas | `models/` (modelos entrenados; también `*.ckpt`, `*.pt`) |
| `results/`: lista explícita de CSV, JSON y parquet oficiales (centinelas incluidos), `baseline_results_dev.csv` (réplica FOODS_3 que cita el manuscrito) y `results/tuning/` (`tft_best_params.json`, `tft_trials.csv`, extracto de log) | Resto de `results/` (por ejemplo `baseline_metrics_dev.json`, `00_eda_summary.txt`, `data_quality_report.html`, `results/notebooks_dev/`, el journal de Optuna) |
| `figures/`: `fig1` a `fig4`, `reconciliation_heatmap_{val,test}.png`, las 2 figuras del HPO y los 6 PDF del manuscrito (`results_*.pdf`, regenerables con `make results-figures`; `methods_*.pdf`, con `make methods-figures`, que requiere `data/processed/m5_long`) | `figures/00_eda_*.png` (salida del notebook 00) |
| `docs/`: `SERVER.md`, `feature_catalog.md`, `template.tex`, manuscrito LaTeX (`docs/manuscript/`) y este documento | `_archivo/` (solo originales de planificación: plan maestro y sus `.docx`, informe de avance en PDF; el registro de diseño, la referencia del proyecto y el informe al director en Markdown están en el tag `design-log`), `docs/bibliografia/`, `docs/manuscript/WRITING_PLAN.md`, `mlruns/`, `logs/`, `htmlcov/`, `.env`, los tarballs `server_results_*.tar.gz` |

**Registro de diseño.** Los documentos `D-xx` y `H-xx` viven en el tag git `design-log` y no en el árbol de trabajo:

```bash
git show design-log:docs/DECISIONS.md
```

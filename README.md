# Pronóstico jerárquico de demanda con variables macroeconómicas exógenas

**Un framework end-to-end reproducible sobre el M5 Dataset**

Este repositorio contiene el código, los resultados y la documentación de una disertación de la Maestría en Ciencia de Datos (USFQ). El proyecto es un experimento controlado que pone a prueba si 20 indicadores macroeconómicos de FRED mejoran el pronóstico de un Temporal Fusion Transformer (TFT) sobre la jerarquía de ventas del M5 de Walmart. La arquitectura y los hiperparámetros se mantienen fijos y solo cambia el conjunto de variables de entrada. El pipeline controla la fuga de información de principio a fin y cubre datos → variables → modelos → evaluación → reconciliación jerárquica. Cada etapa se reproduce con un Makefile, versiones fijas de las dependencias y semillas fijas.

## 1. Pregunta de investigación e hipótesis

**Pregunta principal.** ¿La incorporación de indicadores macroeconómicos de FRED en un TFT reduce de forma estadísticamente significativa el WRMSSE frente al mismo modelo sin dichas variables?

**Hipótesis H₁:** WRMSSE(TFT B) < WRMSSE(TFT A), con p < 0,05 mediante bootstrap pareado de 1.000 réplicas.

**Pregunta secundaria.** ¿Qué indicadores FRED aportan mayor poder predictivo incremental? Se mide con información mutua y SHAP.

| Config. | Variables de entrada | Rol |
|---|---|---|
| A | Historia de ventas, calendario, precio y SNAP | Control |
| B | A + 20 indicadores FRED (z-score y variación interanual: 40 columnas) | Tratamiento |
| C | A + indicadores seleccionados por información mutua (2 superaron el filtro) | Pregunta secundaria, solo LightGBM |

## 2. Datos

- **M5 (Walmart):** 30.490 series producto-tienda, 1.941 días y una jerarquía de 12 niveles con 42.840 series en total.
- **FRED:** 20 series macroeconómicas (catálogo y variables derivadas en [`docs/feature_catalog.md`](docs/feature_catalog.md)).
- **Partición temporal:** entrenamiento 2011–2014, validación 2015 (13 orígenes rodantes de 28 días, 364 de los 365 días de 2015) y prueba 2016 (5 orígenes de 28 días: 140 días evaluados dentro de los 143 días calendario del periodo de prueba, de 2016-01-01 a 2016-05-22). El horizonte es de 28 días, el oficial del M5. No se usa validación cruzada aleatoria porque mezclaría pasado y futuro.
- **Métrica:** WRMSSE, la métrica oficial del M5, implementada y verificada desde cero. Pondera cada serie por su peso en ventas y promedia los 12 niveles de la jerarquía.
- **Evaluación única en prueba:** el conjunto de prueba se evalúa una sola vez. Un archivo centinela en el código impide repetirla. Los criterios para interpretar cada análisis se fijaron antes de ver sus resultados.
- **Prevención de fuga de información en tres capas:**
  1. cada dato macro entra según su fecha real de publicación;
  2. las variables de ventas usan solo información disponible en el origen del pronóstico;
  3. la macro lleva un rezago adicional de 2 meses para estar disponible en los 28 días del horizonte.

## 3. Resultados principales

WRMSSE, menor es mejor. TFT: ensamble de 3 semillas por configuración.

| Indicador | Validación 2015 | Prueba 2016 |
|---|---:|---:|
| TFT A, sin macro | 0,7362 | 0,7068 |
| TFT B, con macro | 0,9391 | 0,8793 |
| **Brecha B − A, evaluación principal** | **+27,5 %** | **+24,4 %** |
| Brecha B − A, con el defecto de predicción corregido | +11,2 % | +6,3 % |
| Mejor modelo: LightGBM A (tweedie) | 0,6539 | 0,6461 |

Contrastes en prueba 2016 (bootstrap pareado de 1.000 réplicas):

| Contraste | WRMSSE A | WRMSSE B | Δ (B − A) | IC 95 % de Δ |
|---|---:|---:|---:|---:|
| TFT (resultado principal) | 0,7068 | 0,8793 | +24,4 % | [+0,156; +0,190] |
| LightGBM tweedie | 0,6461 | 0,6744 | +4,4 % | [+0,022; +0,036] |
| LightGBM regression | 0,6476 | 0,6638 | +2,5 % | [+0,012; +0,021] |

En los tres contrastes el intervalo es enteramente positivo: la Config. B es significativamente peor.

![Figura 1. WRMSSE en prueba 2016 por modelo y configuración.](figures/fig1_ranking_test.png)

*Figura 1. WRMSSE en prueba 2016 por modelo y configuración.*

![Figura 2. Diferencia de WRMSSE (B − A) por nivel jerárquico.](figures/fig2_brecha_por_nivel.png)

*Figura 2. Diferencia de WRMSSE (B − A) por nivel jerárquico en prueba 2016. El daño se concentra en los niveles agregados.*

![Figura 3. Brecha B − A antes y después de corregir el defecto de predicción.](figures/fig3_sensibilidad_h25.png)

*Figura 3. Brecha B − A antes y después de corregir el defecto de predicción, con IC 95 % del bootstrap pareado.*

![Figura 4. WRMSSE en prueba 2016 por modelo y estrategia de reconciliación.](figures/fig4_reconciliacion_test.png)

*Figura 4. WRMSSE en prueba 2016 por modelo y estrategia de reconciliación (en negrita, la mejor de cada modelo).*

## 4. Hallazgos

- **H₁ se rechaza.** La macro no reduce el error del TFT: lo aumenta de forma significativa (+24,4 % en prueba). El orden A < B se mantiene en cada una de las tres semillas.
- **El rechazo es robusto al defecto de tamaño de entrada.** El TFT se entrenó con 168 días de historia pero predijo con 112, y la librería completó con ceros los días faltantes sin avisar. Al repredecir con 168 días sin reentrenar, la brecha baja a +6,3 % (IC 95 % [+0,036; +0,047]). Cambia la magnitud, no la conclusión.
- **Se replica en otra familia de modelos.** LightGBM con macro también empeora en prueba (+4,4 % con tweedie, +2,5 % con regression), con un efecto mucho menor. LightGBM sin macro es el mejor modelo.
- **El daño se concentra en los niveles agregados (L1–L9).** En los niveles de producto (L10 ítem, L11 ítem × estado, L12 ítem × tienda) es pequeño: entre +1,2 % y +4,2 % en TFT y entre +0,3 % y +0,8 % en LightGBM tweedie (+0,1 % a +0,3 % en regresión), frente a +21 % a +49 % en TFT en L1–L9. El patrón es el mismo en TFT y LightGBM.
- **La reconciliación no mejora a los modelos de ML.** Con bases AutoETS en los agregados, bottom-up es la mejor estrategia en tres de los cuatro modelos. MinT-WLS es la mejor no trivial. TFT B es el único caso en que reconciliar ayuda (−14,6 % frente a su bottom-up), y aun así sigue siendo peor que TFT A. La reconciliación no corrige el efecto de la macro.
- **Pocos indicadores aportan.** Solo 2 de los 20 superan la prueba de información mutua: `TOTALSL` (crédito al consumo) y `UNRATE` (desempleo). En LightGBM B, las 40 columnas macro suman el 3,2 % de la importancia SHAP. La Config. C tampoco mejora (+2,4 % frente a A en validación).
- **Desplazamiento de la distribución macro.** En 2015–2016, 24 de las 40 columnas macro salen del rango de entrenamiento, con valores z de hasta 12,6 (índice del dólar). Este desplazamiento no explica por sí solo todo el daño: **el mecanismo exacto queda abierto**.
- **El subconjunto de desarrollo puede invertir el signo.** En FOODS_3 el resultado de LightGBM en validación tiene el signo contrario al del M5 completo. Un ensayo en un subconjunto no es evidencia del resultado completo.

## 5. Contribuciones y limitaciones

**Contribuciones**

1. Un resultado negativo riguroso sobre el valor de la macro FRED en el pronóstico jerárquico del M5, consistente en dos periodos, dos familias de modelos y una replicación independiente.
2. Un protocolo de prevención de fuga en tres capas para variables exógenas en pronóstico a horizonte.
3. Un framework reproducible de datos a reconciliación, con Makefile, versiones exactas, semillas fijas, pruebas automatizadas y un bloqueo que impide reevaluar la prueba.
4. Evidencia metodológica: un ensayo en subconjunto puede invertir el signo del resultado, y un defecto silencioso de predicción puede multiplicar por casi cuatro (en prueba) una brecha entre modelos.

**Limitaciones**

- La prueba abarca 143 días calendario (los últimos 28 días del M5 no son públicos) y se evalúan 140 en 5 ventanas de 28, así que no es comparable con la tabla de la competencia. La selección de la macro se basa en solo 48 meses efectivos.
- Se evaluó una sola arquitectura de deep learning. Los hiperparámetros se optimizaron sobre un subconjunto, solo con la Config. A, y el óptimo quedó en el borde del espacio de búsqueda. No se incluyeron modelos de demanda intermitente, aunque el 78 % de las series tiene más de la mitad de sus días en cero.
- El bootstrap trata las series de cada nivel como independientes, por lo que los intervalos son algo optimistas.
- Las bases de los agregados en la reconciliación son solo AutoETS.
- El mecanismo del daño queda abierto y no se evalúa el despliegue en producción.

## 6. Estructura del repositorio

```text
.
├── src/
│   ├── config.py            # Rutas, semillas y constantes (lee .env)
│   ├── data/                # Descarga, ETL de M5 y FRED, Feature Store, reporte de calidad
│   ├── features/            # Variables derivadas, selección de macro, escalado, catálogo
│   ├── models/              # SeasonalNaive, LightGBM, TFT, HPO con Optuna, splits
│   ├── evaluation/          # WRMSSE, jerarquía, bootstrap pareado, desplazamiento macro
│   └── reconciliation/      # Bases AutoETS y reconciliación jerárquica (BU, TD, MinT)
├── notebooks/
│   ├── 00_eda_initial.ipynb            # EDA inicial del M5
│   ├── 01_etl_pipeline.ipynb           # Prototipo del ETL (lo estandarizado vive en src/data)
│   ├── 02_eda_macro_correlation.ipynb  # Correlación macro-ventas y selección por MI + CCF
│   ├── 03_feature_engineering.ipynb    # Verificación visual de las variables sobre series reales
│   ├── 04_baseline_experiments.ipynb   # Baselines sobre el subconjunto FOODS_3
│   ├── 04b_baseline_full_results.ipynb # Baselines sobre el M5 completo frente a FOODS_3
│   ├── 05_dl_experiments.ipynb         # TFT A vs. B sobre FOODS_3
│   ├── 06_macro_shift_diagnostic.ipynb # Desplazamiento de la macro y sesgo por nivel
│   ├── 07_reconciliation.ipynb         # Reconciliación jerárquica
│   └── 08_final_results.ipynb          # Resultados oficiales sobre el M5 completo
├── tests/                   # Suite pytest (696 tests, cobertura del 83 %; el umbral exigido es 80 %)
├── scripts/
│   ├── server/              # Scripts del servidor (setup, pipeline, TFT, HPO, reconciliación, H-25, empaquetado)
│   ├── make_figures.py          # PNG fig1..fig4 del README, desde results/
│   ├── make_methods_figures.py  # PDF vectoriales de Métodos (requiere data/processed/m5_long)
│   ├── make_results_figures.py  # PDF vectoriales de Resultados, desde results/
│   └── import_results.sh        # Importa en local el tarball del servidor
├── results/                 # Artefactos versionados por etapa (métricas, bootstrap, HPO, reconciliación)
├── figures/                 # Figuras finales (fig1..fig4), HPO, reconciliación y los 6 PDF del manuscrito
├── docs/
│   ├── PROJECT_SUMMARY.md   # Documento de cierre: resumen del proyecto, resultados y estado
│   ├── SERVER.md            # Anexo operativo del servidor y solución de problemas
│   ├── feature_catalog.md   # Catálogo de variables generado desde el registro
│   ├── template.tex         # Plantilla del manuscrito
│   └── manuscript/          # Manuscrito
├── data/                    # NO versionado: datos crudos y procesados
├── models/                  # NO versionado: modelos entrenados
├── LICENSE                  # Licencia MIT del código
├── environment.yml          # Entorno conda con versiones fijadas
├── Makefile                 # Un target por etapa del pipeline
└── .env.example             # Plantilla de credenciales y rutas
```

Fuera de git (se regeneran o viven solo en local): `_archivo/` (documentos de trabajo), `figures/00_eda_*.png` (salidas del notebook 00), los resultados de desarrollo (`results/notebooks_dev/` y demás salidas de `--dev`) y los datos, modelos y pronósticos por serie.

Documento de cierre del proyecto: [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md).

## 7. Reproducción paso a paso

### 7.1 Requisitos

| | Local (desarrollo) | Servidor (corridas completas) |
|---|---|---|
| Referencia usada | Portátil de 16 núcleos, 31 GB de RAM, sin GPU CUDA | NVIDIA H200 de 141 GB, 128 GB de RAM |
| Qué permite | Pruebas, datos, variables y el subconjunto FOODS_3 | M5 completo, TFT, HPO y reconciliación |
| RAM mínima | 16 GB para el subconjunto de desarrollo | 40 GB para datos, variables y baselines; más para el TFT (ver `docs/SERVER.md`) |
| GPU | No necesaria | CUDA, solo para el TFT |

Además se necesitan:

- conda o mamba y git;
- una clave de la [API de FRED](https://fred.stlouisfed.org/docs/api/api_key.html);
- credenciales de la API de Kaggle (<https://www.kaggle.com/settings>, sección API, "Create New Token").

### 7.2 Entorno local

```bash
git clone https://github.com/FerF17/mad_disertacion.git
cd mad_disertacion

make setup                              # con conda
# o, más rápido:  mamba env create -f environment.yml
conda activate hierarchical-forecasting

cp .env.example .env                    # completar FRED_API_KEY, KAGGLE_USERNAME y KAGGLE_KEY
make check-env                          # imprime las versiones clave sin errores
make test                               # suite pytest; exige cobertura >= 80 %
```

El archivo `.env` está en `.gitignore`: no se commitea nunca. El entorno instala `torch` en su build de CPU. Si cambia una versión (por ejemplo `numpy`), recrear el entorno con `make update-env` en lugar de forzarla a mano.

### 7.3 Local: datos y variables

Descarga del M5 (~3 GB) y de FRED, y construcción de las capas procesadas:

```bash
make data              # M5 + FRED (idempotente)
make etl-all           # ETL, Feature Store y reporte de calidad
make features-all      # selección de macro, escalador, features_final y catálogo
make etl-check         # verifica las capas procesadas
make features-check    # verifica features_final (V1/V2/V3 y contrato)
```

**Subconjunto de desarrollo FOODS_3** (8.230 series de un solo departamento) para iterar rápido:

```bash
make etl-m5-dev feature-store-dev features-dev
make baselines-dev     # baselines en dev
make tft-dev           # TFT A y B, semilla 1 (TFT_MAX_STEPS=N limita los pasos)
make reconcile-dev     # humo de la reconciliación sobre FOODS_3
```

> Los resultados en dev son pruebas de humo para verificar que el código funciona. **No son reportables**: en este mismo proyecto el subconjunto llegó a invertir el signo del resultado del M5 completo.

### 7.4 Servidor: pipeline completo

Las corridas largas (M5 completo, TFT, HPO, reconciliación) se ejecutan en el servidor. Recursos, tiempos medidos y solución de problemas: [`docs/SERVER.md`](docs/SERVER.md).

```bash
# En el servidor (requiere git, conda, y un .env copiado con scp desde local)
git clone https://github.com/FerF17/mad_disertacion.git && cd mad_disertacion
make server-setup                 # entorno, GPU, .env y RAM; imprime cómo reinstalar torch con CUDA

tmux new -s pipeline              # recomendado: sobrevive a la desconexión SSH
make server-run STAGE=data        # descarga + ETL (= bash scripts/server/run_pipeline.sh data)
make server-run STAGE=features    # feature engineering
make server-run STAGE=baselines   # SeasonalNaive + LightGBM A/B/C + SHAP
                                  # STAGE admite: all | data | features | baselines | tft | tft-test | check
                                  # (all = data + features + baselines + TFT de validación + empaquetado;
                                  #  no incluye el HPO, así que úsese solo con results/tuning/ ya presente)

make etl-m5-dev feature-store-dev features-dev   # subconjunto FOODS_3, requerido por el HPO
make tft-tune                     # HPO con Optuna (FOODS_3, Config. A, 4 GPU) -> results/tuning/
make tft                          # TFT A y B x 3 semillas, ensambles y gate (validación)
make tft-test                     # TFT en prueba 2016 (una sola vez, ver aviso)
make reconcile                    # reconciliación en validación
make reconcile-test               # reconciliación en prueba (una sola vez)
make tft-h25                      # sensibilidad al tamaño de entrada (validación)
make tft-h25-test                 # sensibilidad en prueba (una sola vez)
make server-pack                  # empaqueta resultados, logs y modelos en un .tar.gz
```

Luego, en la máquina local, se traen y se importan los resultados:

```bash
scp usuario@servidor:~/mad_disertacion/server_results_*.tar.gz .
make import-results TARBALL=server_results_<host>_<timestamp>.tar.gz
```

> **Aviso: la prueba 2016 está protegida por archivos centinela.** `make tft-test`, `make reconcile-test` y `make tft-h25-test` se niegan a correr si ya existen `results/test_results.csv`, `results/reconciliation_test.csv` y `results/h25_sensitivity_test.csv`, respectivamente. Los resultados reportados salen de una única evaluación. No se deben repetir. `FORCE=1` existe solo para repetirlas deliberadamente, y eso invalida la garantía de evaluación única.

### 7.5 Regenerar figuras y notebooks

Las figuras se generan con tres scripts, cada uno con su target de make:

| Target | Script | Salida | Requiere |
|---|---|---|---|
| `make figures` | `scripts/make_figures.py` | `figures/fig1..fig4` (PNG del README) | Solo `results/` versionados |
| `make results-figures` | `scripts/make_results_figures.py` | `figures/results_*.pdf` (4 PDF del manuscrito) | Solo `results/` versionados |
| `make methods-figures` | `scripts/make_methods_figures.py` | `figures/methods_eda_m5.pdf` y `methods_macro_shift.pdf` | `data/processed/m5_long` (`make etl-m5`) |

Ninguno necesita GPU. Los 6 PDF del manuscrito están versionados; el contenido se reproduce, pero no bit a bit entre versiones de matplotlib.

Para ejecutar un notebook y guardar sus salidas:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/08_final_results.ipynb
```

| Notebooks | Dónde correrlos |
|---|---|
| `00`–`03` | Local; requieren `make data etl-all features-all` |
| `04`, `04b` | Local (04 sobre FOODS_3); 04b contrasta el M5 completo con los resultados de `results/` |
| `05`, `06`, `07` | Subconjunto FOODS_3; el `05` con GPU entra al perfil completo y sin GPU a un perfil de humo no reportable |
| `08` | Local, sin GPU: lee solo los artefactos versionados de `results/` |

### 7.6 Verificar resultados sin reentrenar

Los artefactos versionados de `results/` permiten comprobar las tablas del README sin reentrenar nada:

- `make baselines-check` verifica `results/baseline_results.csv` (6 corridas de los baselines). Funciona sobre un clon limpio.
- El notebook `08_final_results.ipynb` recalcula tablas y figuras desde los CSV y JSON versionados.
- `make tft-check`, `make tft-test-check` y `make reconcile-check` necesitan los modelos y pronósticos por serie, que **no están versionados** (pesan cientos de MB). Solo funcionan después de `make import-results` con un tarball del servidor, o tras reproducir la corrida en él.

## 8. Comandos make principales

| Comando | Qué hace |
|---|---|
| `make setup` / `make update-env` | Crea o actualiza el entorno conda |
| `make check-env` | Verifica las versiones clave del entorno |
| `make test` / `make test-cov` | Suite pytest, con o sin reporte de cobertura |
| `make lint` / `make format` | flake8; black e isort |
| `make data` | Descarga M5 y FRED (idempotente) |
| `make etl-all` / `make etl-check` | ETL completo / verificación de las capas |
| `make features-all` / `make features-check` | Variables derivadas / verificación de `features_final` |
| `make etl-m5-dev feature-store-dev features-dev` | Subconjunto de desarrollo FOODS_3 |
| `make baselines-all` / `make baselines-check` | Baselines (SeasonalNaive y LightGBM), pesos WRMSSE y SHAP / verificación |
| `make bootstrap-lgbm` | Bootstrap pareado de LightGBM A vs. B/C |
| `make tft-dev` / `make tft` / `make tft-serial` | TFT en dev / completo con 3 semillas en paralelo / completo en serie |
| `make tft-tune` / `make tft-tune-summary` | HPO con Optuna / resumen del estudio |
| `make tft-gate` | Gate de S4 (TFT B vs. TFT A) con bootstrap pareado en validación |
| `make tft-test` / `make tft-test-check` | TFT en prueba (centinela) / verificación |
| `make tft-h25` / `make tft-h25-test` | Sensibilidad al tamaño de entrada en validación / prueba |
| `make reconcile-ets` / `make reconcile` / `make reconcile-test` | Bases AutoETS / reconciliación en validación / en prueba |
| `make reconcile-check` / `make reconcile-dev` | Verificación / humo en FOODS_3 |
| `make server-setup` / `make server-run` / `make server-pack` | Entorno, pipeline y empaquetado en el servidor |
| `make import-results TARBALL=...` | Importa en local el tarball del servidor |
| `make figures` / `make results-figures` / `make methods-figures` | Figuras del README / PDF de Resultados / PDF de Métodos |
| `make mlflow-ui` | UI de MLflow en `localhost:5000` |
| `make help` | Lista todos los comandos |

## 9. Identificadores en el código

Los comentarios del código citan decisiones de diseño y hallazgos con identificadores `D-xx` y `H-xx`. El registro completo de diseño se conserva en el tag de git `design-log`:

```bash
git show design-log:docs/DECISIONS.md
```

## 10. Referencias clave

[1] B. Lim, S. Ö. Arık, N. Loeff y T. Pfister, "Temporal Fusion Transformers for interpretable multi-horizon time series forecasting," *Int. J. Forecasting*, vol. 37, no. 4, pp. 1748–1764, 2021.

[2] S. Makridakis, E. Spiliotis y V. Assimakopoulos, "M5 accuracy competition: Results, findings, and conclusions," *Int. J. Forecasting*, vol. 38, no. 4, pp. 1346–1364, 2022.

[3] M. W. McCracken y S. Ng, "FRED-MD: A monthly database for macroeconomic research," *J. Business & Economic Statistics*, vol. 34, no. 4, pp. 574–589, 2016.

[4] S. L. Wickramasuriya, G. Athanasopoulos y R. J. Hyndman, "Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization," *J. Amer. Statistical Assoc.*, vol. 114, no. 526, pp. 804–819, 2019.

[5] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," en *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 3146–3154.

[6] T. Akiba, S. Sano, T. Yanase, T. Ohta y M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," en *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining*, 2019, pp. 2623–2631.

## 11. Autor y licencia

- **Autor:** Fernando Escobar
- **Programa:** Maestría en Ciencia de Datos, Universidad San Francisco de Quito (USFQ)
- **Director:** Alejandro Proaño
- **Repositorio:** <https://github.com/FerF17/mad_disertacion>
- **Licencia:** el código se distribuye bajo licencia MIT (ver [`LICENSE`](LICENSE)). El manuscrito (`docs/manuscript/`) y las figuras quedan con todos los derechos reservados del autor, salvo indicación contraria.

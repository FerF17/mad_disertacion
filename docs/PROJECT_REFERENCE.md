# Referencia Técnica del Proyecto

**Última actualización:** 2026-10-15
**Sprint actual:** S5 — Reconciliación jerárquica: **cerrado técnicamente; runs ejecutados en el servidor el 2026-10-12 (commit `37c90cb`; H-27/H-28) y sensibilidad H-25 en test el 2026-10-14 (commit `9759b0b`)**. Diseño preregistrado en D-30: pronósticos base de la hoja = oficiales de S3/S4; bases L1–L11 = AutoETS (sin macro, comunes a A y B); estrategias Base/BU/TD/TD_avg/MinT-OLS/MinT-WLS. Resultado (H-27): **BU gana en LightGBM A/B (val 0,6539 / 0,6657) y TFT A (0,7362); MinT-WLS en TFT B (0,8187)**, y el orden se mantiene en test; la brecha A/B del TFT baja de +27,5% a <1% bajo reconciliación, pero B reconciliado sigue peor que A-BU (+11,2% val, +6,2% test, descriptivo). Val y test de S5 consumidos (centinela `results/reconciliation_test.csv`: **no repetir `make reconcile-test`**). Notebook `07_reconciliation.ipynb` ejecutado en el servidor. Sensibilidad H-25 (H-28) hecha en validación y en test: repredecir con 168 días baja la brecha A/B del TFT de +27,5% a +11,2% en val (IC 95% [+0,069; +0,095]) y de +24,4% a +6,3% en test (IC 95% [+0,036; +0,047], d_z 0,23; WRMSSE test A 0,6567 frente a 0,7068 oficial, B 0,6983 frente a 0,8793); H-25 explica ~60% de la brecha de val y ~76% de la de test. D-31 (lectura preregistrada): el IC queda enteramente positivo, así que **el rechazo de H₁ es robusto al defecto**; la magnitud se reporta corregida. `make tft-h25-test` se corrió una sola vez el 2026-10-14 (centinela creado: **no repetir**). La corrección de `predict_windows` en `run_experiment` ya está aplicada en `src/` (commit `9759b0b`; 696 tests, 83,47% de cobertura; solo runs futuros). Pendiente: validación del director (D-24/H-22..H-28/D-30/D-31); D-32 ya fue aceptada (2026-10-13). Ver §16 bis y `docs/SERVIDOR.md`
**Sprint anterior:** S4 — S4 — TFT, Config. A vs B (prueba de H₁): **técnicamente cerrado** (2026-10-08). Fases 0–4 hechas (dataset, entrenamiento, benchmark H-20, HPO H-21); Fase 5 hecha: [GATE CRÍTICO] en validación **NO CUMPLE** (B +27,5%, H-22) y **H₁ rechazada en test 2016** (B +24,4% peor que A, IC 95% [+0,156; +0,190], H-23). Hecho el 2026-10-10: diagnóstico de la hipótesis de H-22 (H-24: desplazamiento macro masivo; sesgo de nivel solo explica en parte la brecha en validación y no en test; mecanismo abierto) y notebooks de documentación 04/04b/05/06 escritos (D-29); el 2026-10-10 los notebooks 04/05/06 se reescribieron como autocontenidos sobre `FOODS_3` (D-29 revisada). **Ejecutados en el servidor el 2026-10-11 (H-26):** el daño de la macro al TFT se reproduce en dev (val +26,6%, test +3,3%, ambos con IC enteramente positivo, Δ>0 en los 12 niveles y concentrado en los agregados; H₁ rechazada); LightGBM no generaliza ni dentro del dev (B −0,34% en val → +23,1% en test). **H-25 confirmado** (el run full predijo con 112 días + 56 de relleno de ceros; efecto sin cuantificar). Pendiente antes de S5: validación del director (D-24/H-22/H-23/H-24/H-25/H-26) y decidir el análisis de sensibilidad de H-25, ver §16
**Próximo sprint:** S7 — escritura de la disertación (S6, API REST, **retirado por D-32**; ver "Enmienda de alcance (13-oct-2026)"). S3 sigue técnicamente terminado con cierre formal pendiente de D-24

> Nota de estado: S2 quedó cerrado en dos commits separados el 13-sep-2026:
> `b9863fb` (`fix(S1)`, bug de Census + categorías MARTS) y `fc98e70`
> (`feat(S2)`, capa gold `features_final/` completa). S3 (código) quedó en
> `1ea18d3` (`feat(S3)`: WRMSSE/RMSSE desde cero, dataset de modelado A/B/C
> con la corrección de H-09, SeasonalNaive + 5 runs de LightGBM
> orquestados); el ajuste de alcance del 26-sep-2026 en `e718a2f`
> (`refactor(scope)`: D-22/D-23/H-14, `docs/SERVIDOR.md`, `scripts/server/`);
> y los resultados del run completo en `d4121df` (`feat(S3)`: resultados
> baseline del servidor universitario). El run sobre el M5 completo (30.490
> series, 13 orígenes de validación 2015) se ejecutó el 2026-10-03 en el
> servidor (`run_pipeline.sh all`, commit `e718a2f`) y se importó con `make
> import-results`. **[GATE] de S3: NO CUMPLE** sobre el M5 completo
> (WRMSSE(B,tweedie)=0,664427 ≥ WRMSSE(A,tweedie)=0,653950) — null finding
> publicable contemplado por R04, no un error; contradice el ensayo dev (H-16).
> Ver §11, `docs/SERVIDOR.md` y D-24/D-25 (pendientes de validación del
> director). `make test` en verde (547 tests, 81,38% de cobertura; H-18 y H-19 resueltos el 2026-10-04).

Documento de estado y handoff: qué existe, cómo funciona y qué falta. El
*porqué* de cada decisión y los hallazgos que afectan al diseño experimental
están en [DECISIONS.md](DECISIONS.md).

---

## Ajuste de alcance (2026-09-26)

Tres cambios de alcance, commiteados en `e718a2f`, se aplicaron al proyecto
el 26-sep-2026: (1) el **US Census
Bureau (MARTS)** se removió por completo del proyecto — `src/data/etl_census.py`,
sus tests, el target `make etl-census`, las constantes `CENSUS_*` y los
artefactos `data/raw/census/`/`census_retail_daily.parquet` fueron
eliminados. Esto es un **resultado negativo documentado**, no un borrado
silencioso: Census se integró en S1, se corrigió en S2 (bug de `time` +
categorías MARTS alineadas al M5 — 4451 Grocery / 452 General Merchandise /
722 Food Services; la categoría 44000 resultó idéntica a `fred_RSXFS`,
corr=1,0), y en la selección MI/CCF de S2 las 3 series Census terminaron
`excluded_not_significant` (n=48 meses) — no aportaron señal que FRED no
tuviera ya. Ver D-22 en `DECISIONS.md`. (2) Los **modelos baseline de S3** se
redujeron de 7 a 2: solo `SeasonalNaive` + LightGBM. Se removieron `Naive`,
`AutoETS` y `AutoARIMA` (ese trío por sí solo consumía 12,61 h de las ~18,8 h
del presupuesto estadístico) y los modelos de demanda intermitente
(`CrostonClassic`, `TSB`, `ADIDA`), que no aportaban valor distinto sobre un
dataset ya evaluado con WRMSSE. `RUN_MATRIX` pasa de 12 a **6 runs**. Ver
D-23 en `DECISIONS.md`. (3) **S4** se acota a comparar únicamente **TFT
Config. A vs B** — `DeepAR` y `N-HiTS` salen del alcance. H₁ no cambia en su
formulación, solo en qué modelo la prueba: WRMSSE(TFT_B) < WRMSSE(TFT_A),
bootstrap pareado, B=1.000, p<0.05. La librería de TFT (`pytorch-forecasting`
o la implementación de `neuralforecast`) queda por decidir; ambas ya están en
`environment.yml`.

El efecto combinado es que el feature store y `features_final/` pierden las
3 columnas `census_*` (39 y 123 columnas respectivamente, antes 42 y 132) y
que el presupuesto de cómputo estadístico del run completo baja de ~18,8 h a
~0,65 h estimadas (solo `SeasonalNaive`) + minutos de LightGBM. **Medido el
2026-10-03:** el bloque baseline completo tardó ~20 min (1.210 s) en el
servidor, `SeasonalNaive` incluido (138,9 s) — ver §11 y H-17.

---

## Enmienda de alcance (13-oct-2026, D-32)

Se **retira la API REST (S6)** y, con ella, **RQ2/H₂**: entregable (2) del plan
(FastAPI, latencia p95 < 200 ms, Docker, locust), capa E5 Serving y la hipótesis
de diseño (p95 < 200 ms y T_rep < 4 h). Decisión del usuario por calendario
(S7 no admite más retraso); **aceptada por el director el 2026-10-13**, mismo
procedimiento que D-22. `src/api/` se eliminó; `fastapi`, `uvicorn` y `locust`
salen de `environment.yml` y `src/api/main.py` de la cobertura. "End-to-end" se
lee como datos → features → modelos → evaluación → reconciliación. La
reproducibilidad se sostiene como propiedad documentada (Makefile, semillas,
tests, centinelas, tiempos de `docs/SERVIDOR.md`), no como hipótesis
contrastada. Limitación a declarar: no se evalúa la viabilidad operativa de
inferencia en producción (trabajo futuro). Cronograma: S5 → S7 → S8; S6 queda
"Retirado (D-32)" sin renumerar. Ver D-32 en `DECISIONS.md`.

---

## 1. Qué es este proyecto

Disertación de Maestría en Ciencia de Datos de Fernando Escobar. Investiga si
incorporar indicadores macroeconómicos del Federal Reserve Economic Data (FRED)
mejora la capacidad predictiva de modelos de series de tiempo sobre el M5
Walmart Dataset (30.490 SKUs × 1.941 días).

**Hipótesis H₁:** un Temporal Fusion Transformer enriquecido con variables FRED
reduce significativamente el WRMSSE frente a un baseline sin covariables
exógenas (p < 0.05, bootstrap pareado, B = 1.000).

El entregable final cubre ETL, feature engineering, la comparativa baseline
(S3: `SeasonalNaive` + LightGBM) y la prueba de H₁ con un Temporal Fusion
Transformer en Config. A vs B (S4), reconciliación jerárquica y ~~una API REST
de inferencia~~ (retirada, D-32). Tras el ajuste de alcance del 26-sep-2026 (ver la sección
anterior), Census Bureau (MARTS) queda fuera del proyecto, S3 se prueba solo
con `SeasonalNaive` + LightGBM, y S4 compara únicamente TFT Config. A vs B
(sin DeepAR ni N-HiTS).

---

## 2. Estado actual

### Completado

| Sprint | Entregables |
|--------|-------------|
| **S0** | Entorno reproducible, estructura del repo, descarga y verificación del M5, catálogo FRED, EDA inicial |
| **S1** | Contratos de datos, ETL M5, capa macro alineada, Census Bureau (**retirado del alcance el 26-sep-2026, ver D-22**), Feature Store base, reporte de calidad |
| **S2** | Census corregido (bug + categorías alineadas al M5) — luego retirado del alcance (D-22), capa gold `features_final/` (123 columnas tras el retiro de Census, antes 132), selección macro MI/CCF sin fuga, escalador z-score train-only, catálogo de features generado, notebooks 02/03, 336 tests / 83,33% cobertura |
| **S3** | WRMSSE/RMSSE desde cero (`src/evaluation/`, 12 niveles, jerarquía verificada — 42.840 series), dataset de modelado A/B/C con la corrección H-09 (rezago macro de 2 meses) y `MODEL_TRAIN_START_EFFECTIVE`, catálogo de baselines reducido a `SeasonalNaive` + LightGBM (D-23) con 6 runs orquestados (`src/models/`), 547 tests / 81,38% cobertura. **Run completo ejecutado el 2026-10-03** en el servidor (M5 entero, 30.490 series, 13 orígenes; ~20 min el bloque baseline). [GATE]: **CUMPLE en dev** (`FOODS_3`, B < A) pero **NO CUMPLE en el M5 completo** (B +1,60% peor que A) — el resultado dev no generalizó (H-16); null finding publicable (R04). Bootstrap pareado (D-25, `results/bootstrap_lgbm_val.json`): A vs B tweedie Δ=+0,0118, IC 95% [−0,0028; +0,0254], p=0,95 — sin diferencia significativa. **Pendiente**: D-24 con el director (H-18/H-19 resueltos el 2026-10-04) — ver §11 y `docs/SERVIDOR.md` |
| **S4** | TFT con `neuralforecast` (D-26): dataset Nixtla A/B (`tft_data.py`), entrenamiento y predicción (`tft.py`), benchmark en la H200 (H-20, D-27) y HPO con Optuna en FOODS_3/Config. A (H-21: 128 / 5,6e-4 / 0,042 / 168, congelados para A y B). Fase 5 (D-28: `run_tft.sh`, `run_dl.py`, `run_test_baselines.py`). **Validación (2026-10-08):** [GATE CRÍTICO] NO CUMPLE (WRMSSE ens. A 0,736 vs. B 0,939; B +27,5%, IC 95% [+0,173; +0,233]; H-22), tratado como null finding (D-24). **Test 2016 (evaluación única, 2026-10-08):** H₁ **rechazada** (TFT A 0,7068 vs. B 0,8793; B +24,4% peor, IC 95% [+0,156; +0,190], p=1,000; H-23); LightGBM A tweedie 0,6461 es el mejor modelo en test y la macro también empeora LightGBM (B tweedie +4,4%). **Diagnóstico (2026-10-10, H-24):** `src/evaluation/macro_shift.py`; 27/40 (val) y 24/40 (test) columnas macro con algún día fuera del rango de train; hipótesis de H-22 parcialmente apoyada en validación para el TFT y no sostenida en test (sesgo de B −1,1% frente a −5,0% de A, y aun así +24,4% peor). Notebooks `04`/`05`/`06` (autocontenidos sobre `FOODS_3`, D-29) y `04b` **ejecutados en el servidor el 2026-10-11** (H-26): TFT dev val +26,6% / test +3,3% (B peor, IC enteramente positivo, daño concentrado en L1–L9; H₁ rechazada también en dev); LightGBM dev B −0,34% en val (n. s.) → +23,1% en test. **H-25 confirmado** en logs y código de `facc77c`/`cd4253d`: el run full predijo con 112 días de historia + 56 de relleno de ceros (efecto sin cuantificar). Pendiente: validación del director (D-24/H-22/H-23/H-24/H-25/H-26). 645 tests recogidos (638 + 7 de `test_macro_shift.py`); cobertura pendiente de re-medir (83,28% con 638) |

### En curso

| Sprint | Estado (2026-10-14) |
|--------|---------------------|
| **S5** | Reconciliación jerárquica (D-30): **runs ejecutados el 2026-10-12 en el servidor** (`make reconcile` val 2.677 s; `make reconcile-test` 1.213 s, una sola vez; centinela de test creado) y notebook 07 ejecutado (H-27). Sensibilidad H-25 hecha en validación (`make tft-h25`, 2026-10-12) y en test (`make tft-h25-test`, 2026-10-14, una sola vez; centinela creado; H-28): brecha A/B +6,3% (val +11,2%), rechazo de H₁ robusto (D-31). Corrección de `predict_windows` aplicada en `src/` (commit `9759b0b`, solo runs futuros). S6 (API REST): **Retirado (D-32, aceptada por el director el 2026-10-13)**. Técnicamente cerrado; falta la validación del director (D-24/H-22..H-28/D-30/D-31). Próximo: S7 (escritura) |

### Artefactos de datos disponibles

| Ruta | Filas / tamaño | Descripción |
|------|----------------|-------------|
| `data/raw/m5/` | 476 MB, 5 CSV | M5 crudo con checksums MD5 |
| `data/raw/fred/` | 20 series | Series macro 2010-01 → 2016-12 |
| ~~`data/raw/census/`~~ | — | **Removido del alcance el 26-sep-2026** (ver D-22) — Census (MARTS) resultó `excluded_not_significant` en la selección MI/CCF de S2, sin señal única sobre FRED |
| `data/processed/m5_long/` | 59.181.090 · 89 MB | Ventas long + calendario + precio |
| `data/processed/m5_long_dev/` | 15.974.430 | Subset `FOODS_3` — confirmado en disco (ver H-06) |
| `data/processed/fred_daily.parquet` | 1.969 × 20 | Macro alineada con rezago de 1 mes |
| ~~`data/processed/census_retail_daily.parquet`~~ | — | **Removido** junto con Census (D-22) |
| `data/processed/feature_store/` | 59.181.090 × 39 · ~313 MB | Capa base *silver* (39 columnas tras el retiro de Census: 19 id/calendario + 20 `fred_*`, antes 42 con 3 `census_*`) |
| `data/processed/feature_store_dev/` | — | Subset dev de la capa base — confirmado en disco (ver H-06) |
| `data/processed/features_final/` | **59.181.090 × 123 · ~2,0 GB, 60 Parquet** | Capa gold de S2 — lags, rolling, calendario, banderas, macro z-score/YoY (antes 132 columnas con Census, D-22) |
| `data/processed/features_final_dev/` | — | Subset dev de la capa gold |
| `results/data_quality_report.html` | 15 KB | Auditoría del feature store |
| `results/macro_scaler.json` | 20 columnas | Escalador z-score (train-only, `train_end=2014-12-31`, `ddof=0`, `n_days=1433`) — antes 23 columnas (3 `census_*` retiradas, D-22) |
| `results/macro_feature_selection.json` | 20 indicadores | Selección MI/CCF (`n_months=48`), `config_c_columns`, `config_c_deficit` (ver H-07/H-08) — antes 23 indicadores (D-22) |
| `results/macro_selection_matrix.csv` | 20 × 16 × 3 | Matriz completa de MI/CCF por serie agregada y transformación |
| `docs/feature_catalog.md` | 236 líneas, 84 columnas derivadas | Catálogo generado (no editar a mano). **Corregido y regenerado el 2026-10-15:** el rationale de `is_active` en `registry.py` ya no afirma que sea el denominador oficial del WRMSSE (H-11). Desde el 26-sep ya no contiene columnas `census_*` (D-22) |
| `results/wrmsse_weights.parquet` | 2 scopes (`validation`/`test`) × 12 niveles | Escalas + pesos del WRMSSE, commiteado (S3) — ver H-11/H-12/D-20 |
| `results/baseline_results_dev.csv` / `baseline_metrics_dev.json` | 6 filas (dev, `FOODS_3`) | Resultado del ensayo en dev (no commiteado, no comparable con la literatura del M5) — ver la sección de módulos de S3. Reentrenado el 26-sep-2026 sin Census (antes 12 filas / 7 modelos, D-23). **Superado por el run completo: el resultado dev no generalizó (H-16)** |
| `results/baseline_results.csv` / `baseline_metrics.json` / `shap_baseline_lgbm.csv` | 6 filas (M5 completo) | **Generados** el 2026-10-03 en el servidor y commiteados en `d4121df` (`make import-results`). `shap_baseline_lgbm.csv` se calcula sobre LightGBM Config. B forzado (H-14) |
| `data/processed/forecasts/` | `lgbm_{config}_{objective}_val.parquet` | Pronósticos de LightGBM por serie del run **full** (servidor, 2026-10-03; no versionado). Desde H-18 (resuelto 2026-10-04) `pack_results.sh` los empaqueta e `import_results.sh` los extrae aquí. `lgbm_B_tweedie_val.parquet` corresponde al reentrenamiento de `shap-analysis` (0,665709), no a la fila del CSV (0,664427) — ver H-19 |
| `data/processed/forecasts_dev/` | `lgbm_*` (dev) y `model=/origin_d=` de SeasonalNaive | Pronósticos del run dev (`FOODS_3`, 26-sep). En dev el booster es `models/lgbm_{c}_{o}_dev.txt` (`artifact_paths`, H-18) |
| `results/test_results.csv` / `baseline_results_test.csv` | 13 filas / 5 filas (test 2016) | **Evaluación única en test (D-21, 2026-10-08)**: TFT A/B × semillas 1–3 + ensambles y LightGBM A/B (tweedie, regression) + SeasonalNaive; WRMSSE por nivel (H-23) |
| `results/bootstrap_tft_val.json` / `bootstrap_tft_test.json` | 1 comparación cada uno | Bootstrap pareado A vs B del TFT (ensambles; D-25, B=1.000). El campo `method` del de test dice "13 ventanas" por error: son 5 (H-23) |
| `results/bootstrap_lgbm_test.json` | 2 comparaciones | Bootstrap pareado LightGBM A vs B en test (análisis secundario, B=1.000, semilla 42): tweedie +4,39% (IC [+0,022; +0,036]), regression +2,50% (IC [+0,012; +0,021]); ambas peores con macro (H-23) |
| `results/tft_gate_val.json` | — | [GATE CRÍTICO] de validación de S4 (NO CUMPLE, H-22) |
| `results/dl_results.csv` | — | Resultados de validación de TFT A/B (por semilla y ensamble) |
| `results/macro_shift_ranges.csv` / `macro_shift_bias.csv` / `macro_shift_summary.json` | rangos macro por columna y periodo / sesgo por modelo, nivel y ventana / resumen | Diagnóstico H-24 (`python -m src.evaluation.macro_shift [--force]`, ~3 min, solo lectura). Versionados vía excepción en `.gitignore`; los lee el notebook 06 |
| `notebooks/04_baseline_experiments.ipynb` / `05_dl_experiments.ipynb` / `06_macro_shift_diagnostic.ipynb` | — | Notebooks **autocontenidos** sobre `FOODS_3` (D-29 revisada, 2026-10-10): ETL desde `data/raw/`, features, LightGBM/SeasonalNaive (04), TFT A/B (05) y diagnóstico macro (06) escritos en las celdas, sin importar `src/` salvo la celda opcional `NB_CROSSCHECK=1`; salidas en `results/notebooks_dev/` (no versionado); orden 04 → 05 → 06. **Ejecutados en el servidor y commiteados con salidas el 2026-10-11** (`c3db8b3`; resultados en H-26) |
| `notebooks/04b_baseline_full_results.ipynb` | — | Lee artefactos del run full (`NB_RECOMPUTE=1` recalcula en memoria); contraste dev vs. full |
| `notebooks/01_etl_pipeline.ipynb` | — | **Añadido el 2026-10-15.** Prototipo del ETL de S1 que se estandarizó en `src/data/`: verificación de crudos (MD5, catálogo FRED), contratos pandera, `m5_long`, `fred_daily` (rezago de 1 mes, sin look-ahead) y `feature_store` sobre el M5 completo, más auditoría de calidad. Sin importar `src.data` (salvo `NB_CROSSCHECK=1`); escribe en `results/notebooks_dev/01/` y compara partición por partición contra `data/processed/`. Pendiente de ejecutar |
| `data/processed/forecasts/` (`tft_*_{val,test}.parquet`, `lgbm_*_test.parquet`, `snaive_test.parquet`) | — | Pronósticos del TFT y de los baselines en validación y test (no versionados). Los `*_val/_test.parquet` del TFT, LightGBM y SeasonalNaive ya están importados en local (2026-10-10, tarball `server_results_4a57c1060526__20261011_002908.tar.gz`) |

### Métricas verificadas

- Reconstrucción completa desde cero: **40,4 s** (criterio de aceptación: < 30 min)
- Look-ahead bias: **0 fugas en 59.181.090 filas** (capa base) + verificación V1/V2/V3 sobre `features_final/` (endógena y macro) + `assert_macro_available_at_origin` sobre el dataset de modelado (H-09, S3)
- Suite de tests: **696 tests**, **83,47% de cobertura** (2026-10-14, commit `9759b0b`; 694 / 83,45% el 2026-10-11 tras S5: +33 de `test_reconciliation.py` y +16 de `test_tft_repredict.py`); en S3 eran **547 tests**, **81,38% de cobertura** sin exclusiones (S3; ver §13; flake8 limpio) — antes 531/81,58%; había bajado de 554/81,89% al retirar `test_etl_census.py` junto con Census (D-22)
- Conteo exacto del M5: 30.490 × 1.941 = 59.181.090 ✓ (verificado también en `features_final/`, 123 columnas tras D-22)
- `features_final/` verificado end-to-end con `--check-only`: V1 (nulos exactos), V2 (recomputación numpy), V3 (cota causal + R07 tras re-particionado), contrato pandera y composición idéntica a la capa base — todo OK
- S5 (2026-10-12, H-27): BU reproduce el WRMSSE de los parquets oficiales en los 4 modelos y 2 splits (assert < 1e-9; única diferencia, LightGBM B val 0,665709 frente a 0,664427, por el reentrenamiento de SHAP, H-19). Mejor estrategia por modelo (val / test): LightGBM A **BU** 0,6539 / 0,6461; LightGBM B **BU** 0,6657 / 0,6744; TFT A **BU** 0,7362 / 0,7068; TFT B **MinT-WLS** 0,8187 / 0,7507 (BU: 0,9391 / 0,8793). Brecha A/B del TFT bajo MinT-WLS: +0,93% val / +0,83% test
- Sensibilidad H-25 (H-28; val 2026-10-12, test 2026-10-14): WRMSSE del ensamble TFT repredicho con 168 días. Val: A 0,7298 (−0,9%), B 0,8117 (−13,6%); brecha A/B +27,5% → +11,2%, IC 95% [+0,069; +0,095] (~60% de la brecha explicada). Test: A 0,6567 (oficial 0,7068, −7,1%), B 0,6983 (oficial 0,8793, −20,6%); brecha A/B +24,4% → +6,3%, IC 95% [+0,036; +0,047], d_z 0,23 (~76% explicada). Lectura preregistrada (D-31): IC enteramente positivo, el rechazo de H₁ es robusto al defecto; magnitud reportada corregida
- Jerarquía del M5 verificada (S3): **42.840 series en 12 niveles** (1, 3, 10, 3, 7, 9, 21, 30, 70, 3.049, 9.147, 30.490) — ver `src/evaluation/hierarchy.py`
- [GATE] de S3 sobre el subset dev `FOODS_3`, reentrenado el 26-sep-2026 sin Census: **CUMPLE** (WRMSSE(B)=0,267350 < WRMSSE(A)=0,284674, −6,1%); superado por el run completo. El valor de B previo, con Census, era 0,266499 — una diferencia de ~0,0009, prácticamente nula (D-22)
- [GATE] de S3 sobre el **M5 completo** (servidor, 2026-10-03, 13 orígenes de validación 2015): **NO CUMPLE** (WRMSSE(B,tweedie)=0,664427 ≥ WRMSSE(A,tweedie)=0,653950; B +1,60% peor que A; C +2,42% peor que A). Null finding publicable contemplado por R04, no un error; bootstrap pareado (D-25): ninguna comparación macro mejora a A con significancia (A vs B tweedie p=0,95; A vs C tweedie, C significativamente peor; A vs B regression p=0,10) — ver §11, H-16 y H-19

### Pendientes que bloquean sprints futuros

| Pendiente | Bloquea | Referencia |
|-----------|---------|------------|
| Decisión D-24 con el director: el [GATE] NO CUMPLE de S3 no bloquea S4 (R04); no se redefine la Config. B a posteriori; cualquier cambio de diseño de covariables del TFT se declara antes de ver resultados de TFT y se justifica por H-16 | Cierre formal de S3 / diseño de S4 | D-24 (propuesta, pendiente), H-16, R04 |
| Decidir la librería TFT y el protocolo de HPO (D-26), más la propuesta de media de 3 semillas, con el director | Arranque de S4 | D-26 (propuesta, pendiente), §16 |
| Revisión cruzada de R07 con el director, ahora incluyendo explícitamente H-09 (disponibilidad macro a horizonte) | S4 | D-02, D-12, H-09, D-15 — ver `INFORME_AVANCE_DIRECTOR.md` §5 |
| Validar con el director: ventana canónica `d ≥ 366`/`MODEL_TRAIN_START_EFFECTIVE`, bandera `is_active`, categorías Census, déficit de Config. C (2 de 10 columnas), sustitución statsmodels→statsforecast | S4 | D-13, D-14, D-16, D-18, H-05, H-08 — ver `INFORME_AVANCE_DIRECTOR.md` |
| Re-baseline del cronograma S3–S8 (más urgente: 17 semanas nominales de S3–S8 contra ~10 semanas de calendario restante) | S4+ | Decisión #9 de S2, ver `INFORME_AVANCE_DIRECTOR.md` §7 |
| **Decidido por el usuario (D-31), pendiente de validación del director:** (1) sensibilidad H-25 en test (`make tft-h25-test`, centinela propio `results/h25_sensitivity_test.csv`; **hecho el 2026-10-14, una sola vez**); (2) `predict_windows` corregido en `src/` para futuros runs (**hecho**, commit `9759b0b`); (3) presentar H-23 como resultado principal de RQ1 y H-28 (val y test) como robustez. La enmienda D-32 (retiro de la API/S6 y RQ2/H₂) **ya fue aceptada por el director (2026-10-13)** | Cierre de S5 / redacción del Cap. 4 | H-25, H-27, H-28, D-30 |

**Resueltos en S2** (ya no bloquean nada): `CENSUS_API_KEY` solicitada y funcionando
(H-02 cerrado); rezago macro confirmado en 1 mes (D-03); subset dev confirmado en
disco (H-06).

**Resueltos el 2026-10-03/04** (ya no bloquean nada): bootstrap pareado de
LightGBM (D-25, `make bootstrap-lgbm`, 2026-10-03); H-18 (pronósticos en el
tarball y aislamiento dev/full) y H-19 (`shap-analysis` ya no reentrena;
`LGBM_PARAMS` determinista), 2026-10-04; **GPU confirmada** en el servidor
(NVIDIA H200, 141 GB; R03 mitigado) — queda reinstalar torch con CUDA y
verificar `torch.cuda.is_available()` al arrancar S4.

**Resueltos el 2026-10-15** (ya no bloquean nada): rationale de `is_active` en
`registry.py` corregido y `docs/feature_catalog.md` regenerado (H-11; el
catálogo ya no tenía columnas `census_*` desde el 26-sep); `setup.md` actualizado
(numpy 2.4.6 fijado y receta de `torch` con CUDA por pip); excepciones explícitas
en `.gitignore` para los resultados de S4 que ya estaban versionados con
`git add -f`; `notebooks/01_etl_pipeline.ipynb` añadido (prototipo del ETL de S1).

**Resueltos en S3** (ya no bloquean nada): cobertura efectiva del test set —
143 días, `M5_TEST_END_EFFECTIVE`/`M5_TEST_N_DAYS` (H-01, cerrado); columnas
Census fantasma en la Config. B (H-10, cerrado); desbordamiento Int16 en la
escala del RMSSE (H-12, cerrado); `mlflow` 3.15.1 rechazando el backend de
archivos (H-13, cerrado); **run baseline completo** sobre el M5 (30.490 series,
6 runs) ejecutado en el servidor el 2026-10-03 (~20 min; ver H-17 y §11).

---

## 3. Arquitectura del pipeline de datos

Tres capas, con un contrato formal en cada frontera:

```
   raw (bronze)                processed (silver)              features_final (gold)
   ─────────────               ──────────────────              ─────────────────────
   m5/*.csv          ─┐
   fred/*.csv         ├──►  m5_long/          ─┐
                            fred_daily.parquet ┘──►  feature_store/  ──►  lags, rolling,
                                                       (39 cols, S1)       calendario,
                                                                          banderas,
                                                                          macro z-score/YoY
                                                                          (123 cols, S2)
```

(Census Bureau/MARTS fue removido del alcance el 26-sep-2026 — ver D-22 — y
ya no aparece en el diagrama ni en el pipeline.)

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
make feature-store # join de las dos capas          → feature_store/ (39 cols)
make quality-report# auditoría                      → results/*.html
# make etl-all encadena las cuatro últimas (S1)

make macro-selection # MI + CCF sin fuga, solo train → results/macro_feature_selection.json
make macro-scaler    # z-score, solo train            → results/macro_scaler.json
make features         # capa gold                     → features_final/ (123 cols)
make features-check   # V1/V2/V3 + contrato            sobre features_final/
make feature-catalog  # catálogo generado              → docs/feature_catalog.md
# make features-all encadena las cinco últimas (S2)
```

(`make etl-census` ya no existe — Census fue removido del alcance el
26-sep-2026, ver D-22.)

---

## 4. `src/config.py` — la columna vertebral

Único punto de entrada de configuración. Ningún otro módulo llama a
`load_dotenv` ni lee `os.getenv`.

### Paths por capa

| Constante | Valor |
|-----------|-------|
| `RAW_M5_DIR` / `RAW_FRED_DIR` | `data/raw/<fuente>/` — `RAW_CENSUS_DIR` fue removida (D-22) |
| `M5_LONG_DIR` / `M5_LONG_DEV_DIR` | `data/processed/m5_long[_dev]/` |
| `FRED_DAILY_PATH` | `data/processed/fred_daily.parquet` — `CENSUS_DAILY_PATH` fue removida (D-22) |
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

### Alineación macro

| Constante | Valor |
|-----------|-------|
| `FRED_ALIGN_LAG_MONTHS` | `1` |
| `FRED_COLUMN_PREFIX` | `fred_` |
| `DEV_SUBSET_DEPT` | `FOODS_3` |

`CENSUS_API_KEY`, `CENSUS_API_BASE`, `CENSUS_COLUMN_PREFIX` y
`CENSUS_MARTS_CATEGORIES` fueron **removidas de `src/config.py` y de
`.env.example`** el 26-sep-2026 junto con el resto de Census Bureau (D-22).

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

### Census Bureau (MARTS) — removido del alcance

`src/data/etl_census.py` (y su suite `tests/test_etl_census.py`) existió
entre S1 y S3, con degradación al espejo de FRED (`RSXFS`) y procedencia
auditable en `data/raw/census/provenance.json`. Se **removió por completo
del proyecto el 26-sep-2026**: es un resultado negativo documentado, no un
borrado silencioso — las 3 series Census terminaron `excluded_not_significant`
en la selección MI/CCF de S2 (n=48 meses), sin aportar señal única sobre las
20 series `fred_*`. Ver D-22 en `DECISIONS.md` para el contexto completo y las
consecuencias sobre los conteos de columnas.

### `build_feature_store.py` — el join

| Función | Qué hace |
|---------|----------|
| `load_macro_layer()` | Carga la capa FRED alineada (Census fue removido del alcance, D-22); **verifica el rezago** |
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

**Nota (S2):** los 8 módulos CLI de datos y features (`etl_m5.py`,
`etl_fred.py`, `download_m5.py`, `build_feature_store.py`,
`quality_report.py`, `build_features.py`, `scaling.py`, `macro_selection.py`)
reconfiguran `sys.stdout`/`sys.stderr` a UTF-8 en su bloque
`if __name__ == "__main__":` antes de imprimir los símbolos `✓✗→─` que ya
usaban en logs — corrige un `UnicodeEncodeError` en consolas Windows con
codepage cp1252.

---

## 8. `src/features/` — módulos de feature engineering (Sprint S2)

Construyen, sobre `feature_store/`, la capa gold `features_final/` (123
columnas tras el retiro de Census, D-22 — antes 132). Único lugar del
proyecto donde puede aparecer un `shift` o un `rolling_*` sobre `sales` es
`temporal.py::causal_expr`.

| Módulo | Qué hace |
|--------|----------|
| `temporal.py` | Núcleo metodológico: `FeatureSpec`, `causal_expr` (única función que escribe un `shift`/`rolling`), `assert_series_ordered`, `assert_horizon_safe`, `CausalityError` |
| `registry.py` | Única fuente de verdad de las columnas derivadas: genera `SALES_SPECS` (29), `CALENDAR_SPECS` (12), `FLAG_SPECS` (3) y `macro_derived_specs()` (40, antes 46 con Census — D-22) desde las constantes de `config.py`. `features_final_schema()` y `docs/feature_catalog.md` se derivan de aquí |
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

## 9. Esquema del Feature Store base (39 columnas, tras el retiro de Census — D-22)

### Identificadores y calendario (19)

`item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `d`, `date`, `sales`,
`wm_yr_wk`, `sell_price`, `wday`, `month`, `year`, `event_name_1`,
`event_type_1`, `event_name_2`, `event_type_2`, `snap`, `macro_source_month`

### Covariables macro (20)

20 columnas `fred_*`. Hasta el 25-sep-2026 esta familia incluía además 3
columnas `census_*` (`census_marts_4451`, `census_marts_452`,
`census_marts_722` — alineadas al M5 en S2, ver H-05); Census fue removido
por completo del alcance el 26-sep-2026 tras resultar sin señal única en la
selección MI/CCF (D-22).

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

## 10. Esquema de `features_final` (123 columnas, Sprint S2 — 132 antes del retiro de Census, D-22)

Extiende la capa base (39 columnas) con cuatro familias de features derivadas
(84 columnas), generadas desde `src/features/registry.py` y documentadas
columna por columna en `docs/feature_catalog.md`.

| Familia | Nº | Nombres | Tipo | Familia h |
|---|---:|---|---|---|
| Base (capa `feature_store/`) | 39 | sin cambios (20 `fred_*`; ya no hay `census_*`, D-22) | — | — |
| Lags sales | 5 | `sales_lag_{1,7,14,28,365}` | Int16 | H1 (1, 7, 14) / H28 (28, 365) |
| Rolling H1 | 12 | `sales_roll_{mean,std,q25,q75}_{7,14,28}` | Float32 | H1 (offset=1) |
| Rolling H28 | 12 | idem + sufijo `_h28` | Float32 | H28 (offset=28) |
| Calendario | 12 | `day_of_month`, `week_of_year`, `day_of_year`, `is_weekend`, `is_event`, `n_events`, `days_to_next_event`, `days_since_last_event`, `{wday,woy}_{sin,cos}` | Int8/Int16/Float32 | known future |
| Banderas de régimen | 3 | `has_full_history`, `is_active`, `sell_price_available` | Int8 | mask (ver D-13) |
| Macro z-score | 20 | `fred_*_z` | Float32 | known |
| Macro YoY | 20 | `fred_*_yoy` | Float32 | known |

**Total: 39 + 29 (sales) + 12 (calendario) + 3 (banderas) + 40 (macro
derivada) = 123 columnas.**

Las dos familias H1/H28 de `sales_lag_*`/`sales_roll_*` separan **causalidad**
(`f(t)` no contiene `y(t)`, propiedad de la tabla) de **disponibilidad a
horizonte h** (propiedad del esquema de pronóstico) — ver D-12.
`assert_horizon_safe(specs, horizon=M5_FORECAST_HORIZON)` lanza si se usa una
feature H1 donde se exige seguridad a h=28.

**Verificado sobre el artefacto real:** 59.181.090 filas × 123 columnas, 60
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

## 11. `src/evaluation/` y `src/models/` — módulos de Sprint S3

Construyen, sobre `features_final/` (ya cerrada en S2), la métrica oficial
del M5 y los 6 runs de la comparativa baseline del §4.4 del plan maestro
(`SeasonalNaive` + LightGBM, con y sin covariables macro — catálogo reducido
el 26-sep-2026, ver D-23; el plan original contemplaba 7 modelos
estadísticos y 12 runs). Es el instrumento con el que se leerán TODAS las
comparaciones de modelos de S3-S6, incluido el [GATE] de significancia de S4.

### `src/evaluation/`

| Módulo | Qué hace |
|--------|----------|
| `hierarchy.py` | Única fuente de verdad de los 12 niveles jerárquicos del M5: `LEVEL_KEYS`, `LEVEL_EXPECTED_SERIES` (verificados: 1, 3, 10, 3, 7, 9, 21, 30, 70, 3.049, 9.147, 30.490 — 42.840 series en total); `series_id`/`build_series_index`, `aggregate_to_levels`, `verify_hierarchy` (conteo por nivel + coherencia suma(L1)==suma(L12)) |
| `metrics.py` | WRMSSE/RMSSE desde cero. `compute_scales` (escala desde la **primera venta no nula**, no desde `is_active` — Gotcha 2, H-11; cast a `Float64` antes de elevar al cuadrado — Gotcha 1, H-12), `compute_weights` (dólares de los últimos 28 días de train), `rmsse`/`wrmsse_by_level`/`wrmsse` vectorizados, `WrmsseEvaluator` (precomputa escalas/pesos una vez, evalúa forecasts repetidamente), `save_weights`/`load_weights`/`build_wrmsse_artifact` (dos scopes `"validation"`/`"test"` en el mismo artefacto — D-20), `verify_weights_integrity` |
| `tracking.py` | Envoltorio fino sobre MLflow: `start_baseline_run` (backend de archivos; corrige el rechazo de `mlflow==3.15.1` sin `MLFLOW_ALLOW_FILE_STORE` — H-13), `log_design` (hash SHA-256 del conjunto de features, para auditar a posteriori que un run usó exactamente las columnas declaradas), `log_wrmsse`, `log_artifact_file` |
| `macro_shift.py` (S4, H-24) | Diagnóstico de solo lectura del desplazamiento macro y del sesgo por nivel: `macro_period_stats` (rango de las 40 columnas macro de B por periodo, tras el rezago D-15), `bias_by_level` (sesgo medio, relativo, `bias2_mse_share`, `frac_pos_bias`, por nivel y ventana), `monthly_link` (Spearman exploratorio). CLI `python -m src.evaluation.macro_shift [--force]`; no es un target de `make` |

### `src/models/`

| Módulo | Qué hace |
|--------|----------|
| `splits.py` | Protocolo de backtesting: `ForecastWindow` (origen `T`, horizonte `T+1..T+28`), `rolling_origins` (ventanas contiguas sin solapamiento, retrocediendo desde `end`), `validation_windows` (13 orígenes, 2015), `test_windows` (5 orígenes, sobre `M5_TEST_END_EFFECTIVE`, no `M5_TEST_END` — H-01), `d_from_date`/`date_from_d`, `assert_windows_within` |
| `dataset.py` | Ensamblado del dataset de modelado A/B/C: `resolve_feature_specs`/`resolve_feature_columns` (llaman `assert_horizon_safe`), `apply_macro_model_lag` (rezago de modelado de 2 meses — H-09/D-15), `assert_macro_available_at_origin` (verifica H-09 sobre el frame ya ensamblado), `load_modeling_frame` (filtra `is_active==1` solo en `"train"` — D-17; usa `MODEL_TRAIN_START_EFFECTIVE`, no `MODEL_TRAIN_START` — D-16; lanza `DatasetError` si una columna declarada falta en el artefacto — H-10), `encode_categoricals` (mapeo entero determinista, compartido por A/B/C) |
| `baseline_stats.py` | Modelo estadístico vía `statsforecast` (D-18, sustituye a statsmodels del plan): `MODEL_CATALOG` reducido a **`SeasonalNaive`** el 26-sep-2026 (D-23; antes `Naive`, `SeasonalNaive`, `AutoETS`, `AutoARIMA`, `CrostonClassic`, `TSB`, `ADIDA` — 7 modelos), `build_panel` (formato Nixtla `unique_id`/`ds`/`y`), `fit_predict`, `write_forecasts`/`load_forecasts` (particionado `model=/origin_d=`), `verify_forecasts`, `resolve_windows` (guard ruidoso sobre `--split test`) |
| `baseline_lgbm.py` | LightGBM directo a h=28: `_params_for`/`assert_hyperparameters_are_config_invariant` (hiperparámetros idénticos en A/B/C — D-19), `train`/`predict_windows`/`evaluate`, `verify_forecasts` (por ventana, no global — `is_active` hace que las 13 ventanas no compartan universo de series), `feature_importance`/`shap_importance` (RQ3, sobre Config. B — la única con vector macro completo), `save_booster`/`load_booster`, `run_experiment` (entrena + predice + evalúa + loguea en MLflow un `(config, objective)`) |
| `run_baselines.py` | Orquestador único de los **6 runs** del sprint (`RUN_MATRIX`: `SeasonalNaive` + LightGBM `{A,B,C}×tweedie` + `{A,B}×regression` — antes 12 runs / 7 modelos estadísticos, reducido en D-23): `run_all` (idempotente), `evaluate_gate` (el [GATE] de S3 — `WRMSSE_val(B,tweedie) < WRMSSE_val(A,tweedie)`; un resultado negativo es un null finding publicable contemplado por el riesgo R04, nunca un error), `verify_results`, `write_results`/`write_metrics_json` |

```bash
python -m src.evaluation.metrics                       # wrmsse_weights.parquet (scopes validation + test)
python -m src.models.baseline_stats --dev --models SeasonalNaive
python -m src.models.baseline_lgbm --dev --config A
python -m src.models.run_baselines --dev                # los 6 runs + [GATE], modo dev
python -m src.models.run_baselines --check-only
```

### Resultado definitivo sobre el M5 completo (2026-10-03)

Run en el servidor universitario (hostname `4a57c1060526`, commit `e718a2f`,
`run_pipeline.sh all`), M5 entero (30.490 series, 25.858.908 filas de train),
13 orígenes de validación 2015; importado con `make import-results` y
commiteado en `d4121df` (`results/baseline_results.csv`,
`baseline_metrics.json`, `shap_baseline_lgbm.csv`).

| Modelo | Config | Objetivo | Features | WRMSSE (val) | Train (s) | Árboles |
|--------|--------|----------|---:|---:|---:|---:|
| LightGBM | A | tweedie | 36 | 0,653950 | 105,6 | 136 |
| LightGBM | B | tweedie | 76 | 0,664427 | 155,2 | 133 |
| LightGBM | C | tweedie | 40 | 0,669796 | 98,3 | 114 |
| LightGBM | B | regression | 76 | 0,680849 | 182,6 | 312 |
| LightGBM | A | regression | 36 | 0,688059 | 148,2 | 331 |
| SeasonalNaive | — | — | 1 | 1,018983 | 138,9 | — |

**[GATE] de S3 sobre el M5 completo: NO CUMPLE** —
WRMSSE(B,tweedie)=0,664427 ≥ WRMSSE(A,tweedie)=0,653950; B es +1,60% peor que
A y C es +2,42% peor que A. Es un **null finding publicable contemplado por
el riesgo R04**, no un error. Contradice el ensayo en dev (`FOODS_3`), donde B
(0,267350) y C (0,261044) mejoraban a A (0,284674): **el resultado dev no
generalizó al M5 completo** (H-16). Con objetivo `regression` el signo se
invierte: B (0,680849) mejora a A (0,688059) en −1,05%, de modo que el efecto
macro no es robusto al objetivo y su magnitud (~1%) está en el orden del
ruido.

**Delta por nivel jerárquico** (tweedie, WRMSSE por nivel respecto de A):

| Nivel | B vs A | C vs A |
|---|---:|---:|
| L1 | +8,2% | +7,6% |
| L2 | +4,8% | +5,2% |
| L3 | +2,8% | +3,8% |
| L4 | +1,7% | +2,0% |
| L5 | +2,9% | +4,3% |
| L6 | +1,5% | +2,5% |
| L7 | +2,1% | +3,6% |
| L8 | +0,4% | +1,7% |
| L9 | +0,9% | +2,3% |
| L10 | −0,2% | +0,7% |
| L11 | −0,1% | +0,4% |
| L12 | −0,1% | +0,2% |

La macro empeora sobre todo los niveles **agregados** (L1-L9), justo donde a
priori debería ayudar más, y es neutra en los niveles de SKU (L10-L12).
**Hipótesis a verificar (no concluida):** los `fred_*_z` de series con
tendencia (CPI, M2SL, TOTALSL, PCE…) quedan fuera del rango de entrenamiento
en 2015 y los árboles los usan como proxy del tiempo, sin poder extrapolar.

**SHAP** (LightGBM Config. B tweedie, `results/shap_baseline_lgbm.csv`): las
40 columnas macro suman solo el **3,21%** del |SHAP| medio total; la primera
macro aparece en el puesto 21 (`fred_TOTALSL_yoy`, 0,0075), seguida de
`fred_M2SL_yoy` (0,0068). Top-5 global: `sales_roll_mean_28_h28` (0,505),
`item_id` (0,185), `dept_id` (0,137), `sales_roll_std_28_h28` (0,136),
`sales_roll_mean_14_h28` (0,123). `fred_TOTALSL` coincide con una de las 2
columnas de Config. C (H-08).

**Interpretación:** el bootstrap pareado (D-25, 2026-10-03,
`results/bootstrap_lgbm_val.json`) confirma que ninguna configuración macro
mejora a A con significancia: A vs B tweedie Δ=+0,0118 (IC 95%
[−0,0028; +0,0254], p=0,95); A vs C tweedie Δ=+0,0159 (IC [+0,0009; +0,0302],
C significativamente peor); A vs B regression Δ=−0,0072 (IC
[−0,0181; +0,0036], p=0,10). d_z triviales (|d_z|<0,1). El signo depende del
objetivo y la variabilidad entre ejecuciones de la misma config es ~0,0013
(H-19). Ver la tabla completa y la limitación de los niveles con pocas series
en D-25. Dos limitaciones adicionales: el early stopping de LightGBM
usa las mismas 13 ventanas de validación sobre las que se reporta el WRMSSE,
de modo que las cifras de validación son optimistas (sesgo de selección),
aunque afecta por igual a A/B/C (H-15; aceptable bajo D-21 porque la prueba
definitiva de H₁ es sobre test 2016, y S4 debe separar holdout de early
stopping). El resultado no se usa para redefinir la Config. B a posteriori
(D-24).

### Resultado del ensayo en dev (subset `FOODS_3`) — SUPERADO por el run completo

**Superado por el run sobre el M5 completo (arriba): el patrón B < A / C < A de
dev no generalizó (H-16).** Se conserva como evidencia del ensayo.
Reentrenado el 26-sep-2026 tras el retiro de Census y la reducción del
catálogo de modelos (`results/baseline_results_dev.csv`, validación, 13
orígenes):

| Modelo | Config | Objetivo | Features | WRMSSE (val, dev) | Tiempo (s) |
|--------|--------|----------|---:|---:|---:|
| LightGBM | C | tweedie | 40 | 0,261044 | 50 |
| LightGBM | B | tweedie | 76 | 0,267350 | 82 |
| LightGBM | A | tweedie | 36 | 0,284674 | 66 |
| LightGBM | B | regression | 76 | 0,291706 | 65 |
| LightGBM | A | regression | 36 | 0,319412 | 54 |
| SeasonalNaive | — | — | 1 | 0,434898 | 160 |

**[GATE] de S3 en dev: CUMPLE** (WRMSSE(B, tweedie)=0,267350 <
WRMSSE(A, tweedie)=0,284674, −6,1%). Resultado adicional que merece
comentario propio: **C < B** también con objetivo `tweedie` (−8,3% vs. A) —
las 2 covariables curadas de la Config. C (H-08) baten al vector completo de
40 columnas, coherente con que la mayoría de los 20 indicadores candidatos
no tiene señal distinguible del ruido con n=48 meses (H-07): un "déficit" de
Config. C que se convierte en un resultado con contenido para RQ3, no en una
limitación del pipeline. El WRMSSE de B previo (con Census, 82 columnas) era
0,266499 — la diferencia de ~0,0009 tras retirar 6 columnas `census_*`/`_z`/`_yoy`
es prácticamente nula, confirmando que Census no aportaba señal (D-22).
`SeasonalNaive` queda muy por encima de LightGBM en todas las
configuraciones, como se espera de un baseline sin covariables ni
aprendizaje. Formulado con cautela: es dev, un solo subset `FOODS_3`, sin
test de significancia todavía — **estas cifras no son comparables con la
literatura del M5**; los valores definitivos saldrán del run sobre el M5
completo en los servidores de la universidad (ya disponibles, ver arriba).

### Presupuesto de cómputo medido (run en el servidor universitario, 2026-10-03)

**Duraciones reales** (`logs/run_manifest.txt`): etapa `data` 16 s (datos ya
presentes), `features` 78 s, `baselines` 1.210 s (~20 min). **Pipeline total
~22 min.** `SeasonalNaive`: **138,9 s** sobre el M5 completo × 13 orígenes
(~5 s por origen); la estimación previa (benchmark de ~6 ms/serie × 1.000
series, `n_jobs=16`) era ~0,65 h — **sobreestimada** (H-17). Los runs
LightGBM entrenaron entre 98 y 183 s cada uno (tabla de arriba).

**Picos de RAM medidos** (LightGBM, M5 completo, 25.858.908 filas de train):

| Run | Pico de RAM |
|-----|---:|
| A / tweedie | 16,3 GB |
| B / tweedie | 24,2 GB |
| C / tweedie | 19,3 GB |
| A / regression | 21,1 GB |
| B / regression | 30,5 GB |
| Reentrenamiento B para SHAP | 22,6 GB |

El máximo es **30,5 GB**, muy por debajo de la extrapolación previa de
~50-52 GB (desde 14,3 GB en dev), que queda **superada** (H-17).
**Requisito corregido: ≥40 GB de RAM recomendados para S3 (con margen)**; la
cifra de "≥64 GB" queda obsoleta para S3 (puede seguir siendo relevante para
el TFT de S4, aún sin medir).

Tras la reducción de alcance del 26-sep-2026 (D-23), `SeasonalNaive` es el
**único** modelo estadístico — `Naive`, `AutoETS`, `AutoARIMA`,
`CrostonClassic`, `TSB` y `ADIDA` fueron removidos (ese trío
`Naive`+`AutoETS`+`AutoARIMA` consumía 12,61 h de las ~18,8 h del
presupuesto anterior de 7 modelos). Presupuesto estadístico real:
**138,9 s** (la estimación era ≈0,65 h; la de 7 modelos, ≈18,8 h). LightGBM:
98-183 s por run.

**Bloque `make baselines-all` completo:** ~20 min medidos (1.210 s la etapa
`baselines`) — `SeasonalNaive` + los 5 runs de LightGBM + 1 reentrenamiento de
Config. B para SHAP (la estimación previa era ~1-1,5 h). El
Makefile tenía un bug corregido el 26-sep-2026 (H-14): `baselines-all`
encadenaba también `baselines-stats`/`baselines-lgbm` además de `baselines`,
entrenando `SeasonalNaive` y LightGBM Config. A **dos veces**, y
`shap-analysis` calculaba el SHAP sobre LightGBM Config. A (sin covariables
macro, inútil para RQ3) sin `--force`, por lo que si el booster ya existía
en disco el comando salía sin calcular nada. Corregido: `baselines-all`
ahora encadena solo `wrmsse-weights baselines shap-analysis`, y
`shap-analysis` corre `baseline_lgbm --config B --shap --force`. Cualquier
`shap_baseline_lgbm.csv` generado antes de este fix corresponde a Config. A
y no debe usarse para RQ3 — ver H-14. **Desde H-19 (2026-10-04)
`shap-analysis` ya no reentrena:** corre `baseline_lgbm --config B
--shap-only`, que carga el booster existente y calcula SHAP sin sobrescribir
booster ni pronósticos; además `LGBM_PARAMS` añade `deterministic=True` y
`force_row_wise=True`, por lo que un nuevo run no reproducirá bit a bit el
CSV del 3-oct (que sigue siendo el resultado oficial de S3).

**Extrapolación previa (SUPERADA, H-17):** la medición del 26-sep-2026
(Config. B con 76 columnas) dio un pico de 14,3 GB en dev (6,9 M filas),
extrapolado a ~50 GB (`docs/SERVIDOR.md` citaba 13,9 GB / ~52 GB, medición
previa al retiro de Census) y de ahí el requisito de ≥64 GB. La medición real
sobre el M5 completo (máximo 30,5 GB) la reemplaza; el requisito vigente para
S3 es ≥40 GB. `docs/SERVIDOR.md` ya cita las cifras medidas.

Palanca de recorte disponible si hiciera falta: reducir los orígenes de
validación de 13 a 4 (trimestrales) divide todo el coste por 3,25 sin
invalidar H₁, porque el bootstrap pareado remuestrea SERIES (30.490), no
ventanas. Ver `docs/SERVIDOR.md` para la guía operativa completa de
ejecución en el servidor (setup, `tmux`/`nohup`/SLURM, empaquetado e
importación de resultados).

---

## 12. Hallazgos de los datos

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

## 13. Suite de tests

**696 tests · 83,47% de cobertura** (medidas el 2026-10-14, commit `9759b0b`; 694 · 83,45% el 2026-10-11, tras S5; en S3: 547 tests · 81,38%; sin módulos excluidos del cómputo — ver D-08). (Histórico: el 2026-10-10 había 645 tests recogidos, 638 + 7 de `test_macro_shift.py`, con 83,28% de cobertura sobre 638.)
La cobertura baja ligeramente respecto de S2 (83,33%) porque S3 añade
código nuevo (`src/evaluation/`, `src/models/`) más rápido de lo que los
tests alcanzan a cubrir cada rama de manejo de errores; sigue sin exclusiones.
Las cifras bajaron de 554/81,89% tras el retiro de Census el 26-sep-2026
(D-22): se eliminó `tests/test_etl_census.py` junto con el módulo que
cubría.

| Archivo | Qué cubre |
|---------|-----------|
| `test_reconciliation.py` | S5 (D-30): matriz S y sub-árbol estricto, BU = identidad, MinT sobre base coherente, TD conserva el total, recorte ≥ 0 coherente, ETS sin look-ahead, centinela de test, idempotencia (33 tests) |
| `test_tft_repredict.py` | Sensibilidad H-25: usa el `input_size` del modelo cargado (no el default 112), aborta si no es 168, centinela de test propio, idempotencia, formato de salida, no toca artefactos oficiales (16 tests, con mocks) |
| `test_config.py` | Invariantes de configuración, cobertura temporal, alineación, constantes de features (S2) + `TestModelConstants` (S3): H-01 (`M5_TEST_END_EFFECTIVE`/`M5_TEST_N_DAYS`), orígenes de backtest dentro de rango, H-09 (`MACRO_MODEL_LAG_MONTHS > FRED_ALIGN_LAG_MONTHS`) |
| `test_schemas.py` | Los contratos **rechazan** corrupción real, no solo aceptan datos válidos |
| `test_align.py` | **R07** macro: día 1 de mes, frontera entre meses, 29 de febrero, rezago 0 |
| `test_download_m5.py` | Integridad en dos niveles, checksums, credenciales, descarga simulada |
| `test_etl_fred.py` | Caché incompleto, reporte, capa diaria, look-ahead |
| ~~`test_etl_census.py`~~ | **Eliminado el 26-sep-2026** junto con `src/data/etl_census.py` (D-22) — cubría la API mockeada, categorías `4451`/`452`/`722`, procedencia `census_api`, test de colinealidad `44000 ≡ RSXFS` (S2, ver H-05) |
| `test_etl_m5.py` | Unpivot, joins, particionado, idempotencia |
| `test_build_feature_store.py` | Join macro, resolución de `snap`, conteo de filas |
| `test_quality_report.py` | Corrección de lo que el reporte afirma |
| `test_temporal_features.py` | **R07 endógeno** (S2): forma cerrada de lags/rolling, prueba causal por intervención, frontera entre series, input desordenado rechazado |
| `test_registry.py` | El registro genera exactamente las 90 columnas derivadas declaradas, sin duplicados |
| `test_build_features.py` | Particionado no trunca `lag_365`, invariante de nulos (V1), fuga inyectada detectada (V3), idempotencia |
| `test_catalog.py` | Snapshot: el catálogo regenerado coincide con el commiteado |
| `test_macro_selection.py` | Guard anti-fuga, prewhitening CCF, bootstrap por bloques, test de permutación, `config_c_deficit` |
| `test_hierarchy.py` (S3) | Conteo exacto por nivel contra `LEVEL_EXPECTED_SERIES`, coherencia suma(L1)==suma(L12), `(item_id, store_id)` único, un ítem no puede mapear a dos categorías |
| `test_metrics.py` (S3) | **Discriminante de H-12**: salto 0→400 en `Int16` reproduce el desbordamiento sin el cast a `Float64`; **discriminante de H-11**: escala desde `is_active` vs. desde la primera venta no nula da resultados distintos; exclusión y renormalización de series sin escala válida (Σw sigue en 1); dos scopes en el mismo artefacto |
| `test_splits.py` (S3) | `rolling_origins` contiguas y sin solapamiento, remanente al inicio del rango, `ForecastWindow` rechaza horizontes/orígenes inconsistentes, `test_windows` nunca excede `M5_TEST_END_EFFECTIVE` |
| `test_dataset.py` (S3) | `TestMacroModelLagDiscriminant` (par de tests de H-09: uno pasa con el fix, el otro falla sobre el frame sin corregir), `TestDeclaredColumnsExistInTheArtifact` (H-10, contra el artefacto real + columna fantasma inyectada), ventana de entrenamiento compartida por A/B/C (D-16), `is_active` filtra solo en train (D-17) |
| `test_baseline_stats.py` (S3) | `TestUniqueIdRoundTrip` (`make_unique_id`/`split_unique_id` inversas exactas), guard anti-fuga `assert_no_future_in_panel`, guard de acceso a test set |
| `test_baseline_lgbm.py` (S3) | `assert_hyperparameters_are_config_invariant` (D-19), predicciones no negativas con ambos objetivos, `verify_forecasts` por ventana (no global), mapeo categórico ajustado una vez y reaplicado, MLflow con backend de archivos (H-13) |
| `test_macro_shift.py` (S4) | 7 tests de `macro_shift.py` (H-24): estadísticos por periodo, sesgo por nivel e identidad `bias_rel` constante entre niveles, vínculo mensual |
| `test_run_baselines.py` (S3) | `RUN_MATRIX` tiene exactamente 6 runs (reducido de 12 el 26-sep-2026, D-23), `evaluate_gate` (nunca lanza por un resultado negativo del gate, sí por falta de datos), idempotencia de `run_all`, un run que falla no tumba el resto |

**Filosofía:** los tests construyen M5 sintéticos en miniatura — con los 1.941
días reales pero pocas series — y corrompen artefactos a propósito para
comprobar que las verificaciones detectan el fallo. Una verificación que solo
se ejecuta sobre datos correctos no demuestra nada. `scaling.py` se cubre
dentro de `test_macro_selection.py`; `calendar.py` y `flags.py` (100% de
cobertura) se cubren indirectamente a través de las columnas que producen en
`test_build_features.py`; `tracking.py` se cubre dentro de
`test_baseline_lgbm.py` (ninguno de los cuatro tiene un archivo `test_*`
dedicado propio).

```bash
make test                          # todos con cobertura
pytest tests/test_align.py -v      # solo R07
pytest tests/ -k "look_ahead" -v   # todos los tests anti look-ahead
pytest tests/ --no-cov -q          # rápido, sin umbral
```

---

## 14. Comandos del Makefile

### Entorno y calidad

`setup` · `update-env` · `check-env` · `test` · `test-cov` ·
`lint` · `format` · `clean` · `mlflow-ui`

### Datos crudos

`data` · `data-m5` · `data-fred` · `data-check`

### ETL (S1)

`etl-m5` · `etl-m5-dev` · `etl-fred-daily` · `feature-store` ·
`feature-store-dev` · `quality-report` · `etl-all` · `etl-check` (ahora
también verifica `features_final` — ver más abajo)

`etl-census` **ya no existe** — se eliminó junto con `src/data/etl_census.py`
el 26-sep-2026 al retirar Census Bureau del alcance (D-22).

### Feature engineering (S2)

`macro-selection` · `macro-scaler` · `features` · `features-dev` ·
`features-check` · `feature-catalog` · `features-all` (encadena las cinco
anteriores)

### Modelos baseline (S3)

`wrmsse-weights` (escalas + pesos, ambos scopes) · `baselines-stats`
(`SeasonalNaive`, único modelo estadístico tras D-23 — antes 7 modelos) ·
`baselines-lgbm` (LightGBM, config A/tweedie por defecto) · `baselines`
(orquesta los **6 runs** + [GATE] — antes 12) · `baselines-dev` (igual,
sobre `FOODS_3`) · `baselines-check` (verifica los 6 runs) ·
`shap-analysis` (importancia SHAP de LightGBM Config. B sobre el booster
existente, `--shap-only`, sin reentrenar — H-19, RQ3) · `bootstrap-lgbm`
(bootstrap pareado D-25 sobre `data/processed/forecasts`, escribe
`results/bootstrap_lgbm_val.json`; el run actual requiere
`python -m src.evaluation.bootstrap --allow-mismatch B/tweedie` por H-19) ·
`baselines-all` (encadena **solo** `wrmsse-weights`, `baselines` y
`shap-analysis`). `etl-check` ahora también corre
`run_baselines.py --check-only` como último paso.

**Bug fix del Makefile (26-sep-2026, H-14):** `baselines-all` encadenaba
antes también `baselines-stats` y `baselines-lgbm` además de `baselines`,
entrenando `SeasonalNaive` y LightGBM Config. A dos veces (redundante, ya
que `baselines` corre las 6 combinaciones de `RUN_MATRIX`). Además,
`shap-analysis` corría sobre Config. A por defecto —sin ninguna covariable
macro, sin valor para RQ3— y sin `--force`, por lo que si el booster ya
existía en disco el comando salía sin calcular nada, en silencio. Corregido:
`baselines-all` ahora encadena solo `wrmsse-weights baselines
shap-analysis`, y `shap-analysis` ejecutaba
`baseline_lgbm --config B --shap --force` (desde H-19, `--shap-only`). Ver
H-14 y H-19 en `DECISIONS.md`.

### Diagnóstico H-24 y notebooks (S4)

No hay targets de `make` para estos pasos: el diagnóstico se lanza con
`python -m src.evaluation.macro_shift [--force]` (~3 min, solo lectura,
escribe `results/macro_shift_*`), y los notebooks de documentación
(`01`, `04`, `04b`, `05`, `06`, `07`) con `jupyter nbconvert --to notebook --execute
--inplace` en el servidor; ver `docs/SERVIDOR.md`.

### Reconciliación (S5, D-30) y sensibilidad H-25

| Target | Qué hace | Dónde |
|---|---|---|
| `make reconcile-ets` / `reconcile-ets-test` | Bases AutoETS de L1–L11 (12.350 series) por origen → `data/processed/forecasts/ets_levels_{val,test}.parquet` | Servidor (`N_JOBS=16`) |
| `make reconcile` | ETS (si falta) + Base/BU/TD/TD_avg/MinT-OLS/MinT-WLS de los 4 modelos en validación → `results/reconciliation_val.csv`, `bootstrap_reconciliation_val.json`, heatmap, `forecasts/reconciled/` | Servidor |
| `make reconcile-test` | Ídem en test 2016, **una sola vez** (centinela `results/reconciliation_test.csv`) | Servidor |
| `make reconcile-check` | Verifica los artefactos de validación | Cualquiera |
| `make reconcile-dev` | Humo en `FOODS_3` (2 orígenes, 1 hilo, ~18 min; no reportable) | Local |
| `make tft-h25` / `tft-h25-test` | Re-predice los 12 TFT guardados con `input_size=168` (H-25) → `results/h25_sensitivity_{val,test}.csv` (centinela propio en test) | Servidor (1 GPU) |

**Estado (2026-10-14):** `make reconcile` y `make reconcile-test` ya se ejecutaron (centinela de test creado: **no repetir `reconcile-test`**); `make tft-h25` se ejecutó en validación (2026-10-12) y `make tft-h25-test` **se ejecutó una sola vez el 2026-10-14** (commit `9759b0b`, 03:07–03:13 UTC; centinela `results/h25_sensitivity_test.csv` creado: **no repetir**). La corrección de `predict_windows` en `src/` ya está aplicada y solo afecta a runs futuros.

CLI equivalentes: `python -m src.reconciliation.base_ets --split val|test
[--allow-test] [--dev] [--force] [--n-jobs N]`, `python -m
src.reconciliation.hierarchical_reconciliation --split val|test [--allow-test]
[--dev] [--force] [--models ...] [--check-only]` y `python -m
src.models.tft_repredict --split val|test [--allow-test] [--force]
[--check-only]`.

### Servidor universitario

`server-setup` (prepara conda/GPU/`.env`/RAM en el servidor) · `server-run
STAGE=all|data|features|baselines|check` (ejecuta el pipeline) ·
`server-pack` (empaqueta `results/`/`logs/`/`models/`/`mlruns/`/`data/processed/forecasts/` en un
`.tar.gz`) · `import-results TARBALL=ruta` (importa el `.tar.gz` en el repo
local y verifica integridad). Ver `docs/SERVIDOR.md` para la guía operativa
completa (nueva, 26-sep-2026).

---

## 15. Guía de inicio rápido

### Retomar en una máquina ya configurada

```bash
conda activate hierarchical-forecasting
git log --oneline -5
make test          # 696 tests, 83,47% cobertura (2026-10-14)
make etl-check     # verifica las capas de S1 + features_final (S2) + baselines (S3)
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

### Reproducir la comparativa baseline en dev (S3)

```bash
make wrmsse-weights                # results/wrmsse_weights.parquet (ambos scopes)
make baselines-dev                 # los 6 runs sobre FOODS_3 + [GATE] en dev
make baselines-check               # verifica el CSV de resultados completo
```

### Ejecutar el pipeline completo en el servidor de la universidad

Ver **`docs/SERVIDOR.md`** para la guía paso a paso completa (prerrequisitos,
`server-setup`, `server-run STAGE=...`, monitoreo, `server-pack`, traer el
tarball de vuelta e `import-results TARBALL=...`). Resumen rápido:

```bash
make server-setup
make server-run STAGE=all
# ... en local, tras traer el tarball:
make import-results TARBALL=server_results_<host>_<timestamp>.tar.gz
```

---

## 16. Qué viene en S4 — TFT, Config. A vs. B (prueba de H₁)

**Alcance reducido el 26-sep-2026 (D-23):** S4 entrena únicamente un
**Temporal Fusion Transformer**, comparando **Config. A vs. Config. B**
(sin Config. C, que en S3 se mantiene solo como evidencia de RQ3 para
LightGBM). `DeepAR` y `N-HiTS` salen del alcance — no se compararán
arquitecturas de deep learning entre sí en esta disertación; debe
declararse como alcance acotado, no como omisión no discutida. La librería
de TFT se propone en D-26 (`neuralforecast`, pendiente de validación).

Sobre la comparativa baseline de S3 (`results/baseline_results.csv`,
`results/wrmsse_weights.parquet`), S4 entrena TFT_A y TFT_B para responder
RQ1: si el TFT enriquecido con covariables FRED (Config. B) reduce
significativamente el WRMSSE frente al mismo TFT sin ellas (Config. A;
bootstrap pareado, B=1.000, p<0.05). H₁ no cambia en su formulación, solo en
qué modelo la evalúa: WRMSSE(TFT_B) < WRMSSE(TFT_A).

**Decisiones que S4 hereda de S3 y debe respetar:**

- Corrección de disponibilidad macro a horizonte (H-09/D-15): cualquier
  ensamblado de dataset para el TFT que use covariables macro debe pasar por
  `dataset.apply_macro_model_lag` (o su equivalente), nunca leer
  `features_final/` directamente para las columnas `fred_*` (Census ya no
  existe, D-22).
- `MODEL_TRAIN_START_EFFECTIVE` (D-16), no `MODEL_TRAIN_START`, como origen
  de entrenamiento — el máximo de los dos warm-ups (sales y macro `_yoy`).
- `is_active` filtra solo entrenamiento, nunca validación/test (D-17).
- `WrmsseEvaluator.from_artifact(scope=...)` para no re-derivar escalas ni
  pesos — S4 es quien empieza a usar `scope="test"` (D-20), con el test set
  todavía sellado hasta la evaluación final conjunta (D-21).
- Hiperparámetros idénticos entre configuraciones (D-19 es la misma lógica
  que aplica a los modelos DL; ver D-26 para el HPO).
- **H-15:** separar el holdout de reporte del conjunto de early stopping. En
  S3 el early stopping de LightGBM usó las mismas 13 ventanas de validación
  2015 sobre las que se reporta el WRMSSE (cifras optimistas, igual para
  A/B/C); S4 no debe repetirlo.

### Plan concreto de S4 (propuesta, pendiente de validación del director)

**Estado de partida (2026-10-04; Fases 1–4 terminadas a 2026-10-05):** H-18 y
H-19 resueltos; bootstrap pareado de LightGBM ejecutado (D-25); GPU del
servidor confirmada (NVIDIA H200, 141 GB HBM3e; R03 mitigado). Falta
ejecutar la Fase 5 (implementada, D-28) en el servidor. Siguen vigentes la revisión cruzada de R07
(D-02, D-12, D-15), H-11 y el re-baseline del cronograma S3–S8 — ver
`docs/INFORME_AVANCE_DIRECTOR.md` §5–§7.

**Fase 0 — Decisiones (con el director).** Conformidad con D-24 (el gate NO
CUMPLE no bloquea S4) y con D-26 (`neuralforecast`; HPO solo en Config. A y
congelado para B; ≥3 semillas; ajuste final en train+val y evaluación única
en test 2016). Propuesta adicional: el pronóstico principal de cada
configuración es la **media de las 3 semillas** (reduce la varianza de
semilla, que H-19 midió en ~0,0013 en LightGBM), reportando además la
dispersión por semilla.

**Fase 1 — Dataset TFT (`src/models/tft_data.py`).** Formato Nixtla
(`unique_id`, `ds`, `y`), reutilizando `dataset.load_modeling_frame`,
`apply_macro_model_lag` y `MODEL_TRAIN_START_EFFECTIVE`. El TFT aprende de la
historia cruda de `y` (ventana de entrada), no de los `sales_lag_*` /
`sales_roll_*`. Config. A = `futr_exog` de calendario + precio + SNAP/eventos
y `stat_exog` de jerarquía; Config. B = A + las 40 columnas macro
(`_z`/`_yoy`) como `futr_exog` (disponibles en todo el horizonte gracias al
rezago de 2 meses, D-15).

**Fase 2 — Entrenamiento y predicción (`src/models/tft.py`).** Mismas 13
ventanas de validación 2015 y el **mismo esquema de pronóstico** que
LightGBM, para reutilizar sin cambios `WrmsseEvaluator` y
`src/evaluation/bootstrap.py`. Early stopping con holdout separado de las
ventanas de reporte (H-15).

**Fase 3 — Benchmark de coste.** Depuración en `FOODS_3` en CPU local (pocas
épocas); luego medir tiempo/época y memoria en la H200 antes de comprometer
runs largos (las cifras de S1–S3 no aplican, H-17). **Hecho (2026-10-05):**
Config. B sobre el M5 completo, 0,312 s/paso y ~64 s por validación, picos
de 29,2 GB de GPU y ~37,5 GB de RAM, determinista con la misma semilla
(H-20). De ahí `val_check_steps=200`, paciencia 3, TF32 y lotes de
inferencia grandes; peor caso ~31 min por run de B (D-27).

**Fase 4 — HPO con Optuna (`src/models/tune_tft.py`).** En la H200 sobre
`FOODS_3`, solo Config. A; los valores se congelan para B (D-26). 32 trials de
`TFT_TUNE_MAX_STEPS=1.500` pasos en 4 workers (1 por GPU, `make tft-tune`),
`JournalStorage` de archivo (`results/tuning/tft_A_dev.journal`), TPE +
`MedianPruner`; espacio: `hidden_size`, `learning_rate`, `dropout`,
`input_size` (`windows_batch_size` fijo en 1.024: con 4.096 la Config. B
no cabe en la GPU, D-27). Objetivo: mínimo `val_loss` del holdout
de early stopping (nov-dic 2014; las ventanas de 2015 no se usan).
`make tft-tune-summary` escribe `results/tuning/tft_best_params.json` y
`tft_trials.csv` más las figuras `tft_tuning_*.png`; `tft._model_params`
aplica ese JSON, si existe, a A y B por igual (D-27, `docs/SERVIDOR.md`).
**Hecho (2026-10-05):** 35 trials (21 COMPLETE, 14 PRUNED, 0 FAIL; el exceso
sobre 32 es inocuo) en ~25 min de pared y 1,43 GPU-h. Ganador (trial 34):
`hidden_size=128`, `learning_rate=5,59e-4`, `dropout=0,042`, `input_size=168`
(`val_loss=13,2123`; media de los completos 13,514, desviación estándar
0,194). Importancias fANOVA: `input_size` 0,70, `learning_rate` 0,13,
`dropout` 0,13, `hidden_size` 0,04. El ganador cae en el máximo de las
rejillas de `hidden_size` e `input_size` (la esquina más cara), pero no se
amplía el espacio: 256 no cabe en la H200 con la Config. B y la ganancia de
`input_size` ya es menor que el ruido (~0,2). Coste con los ganadores:
0,92 s/paso, 82,9 GB de GPU, ≈81 min en el peor caso por run de B (H-21).

**Fase 5 — Runs finales en el servidor (implementada 2026-10-05; validación
hecha 2026-10-08, test hecho 2026-10-08; ver D-28, H-22, H-23).**

**Validación hecha (2026-10-08):** TFT A y B × 3 semillas sobre el M5 completo
(commit `facc77c`). Ensambles WRMSSE_val: A 0,73625 y B 0,93907; [GATE CRÍTICO]
**NO CUMPLE** (Δ = +0,2028, +27,55%; bootstrap pareado IC 95% [+0,1731;
+0,2327], p=1,000): B es significativamente peor, con el daño en los niveles
agregados L1–L9. Tratado como null finding preregistrado (D-24): se sigue al
test sin cambios. Primera tanda ~52 min. B s3 falló dos veces por CUDA OOM
(GPU 2 con 71,5 GB ocupados por un proceso externo) y se corrió en la GPU 3;
nueva variable `GPU_IDS` en `run_tft.sh` (p. ej. `GPU_IDS="0 1 3"`). Ver H-22.
**Test hecho (2026-10-08, evaluación única D-21; H-23):** reajuste hasta
2015-12-31 (holdout de early stopping: últimos 56 días de 2015) y 5 ventanas de
2016, ~1 h 54 min de pared (2 procesos, GPU 0 y 1; picos de RAM 45–50 GB en B).
**H₁ se rechaza**: ensamble A 0,7068 vs. B 0,8793, Δ=+0,1725 (+24,41%), IC 95%
[+0,1558; +0,1900], p=1,000, d_z=+0,407; el daño sigue en los agregados (L1–L9).
LightGBM A tweedie (0,6461) es el mejor modelo y la macro también lo empeora
(B tweedie +4,4%). **Bootstrap LightGBM en test (secundario, no preregistrado;
`results/bootstrap_lgbm_test.json`, H-23):** B tweedie +0,02833 (+4,39%), IC
95% [+0,02159; +0,03602], d_z=+0,039; B regression +0,01622 (+2,50%), IC
[+0,01153; +0,02111], d_z=+0,016: ambos significativamente peores, con efecto
mucho menor que en el TFT (en validación ninguno era significativo, D-25).
Limitación: A s2 y B s2 llegaron al tope de 3.000 pasos.

| Modelo (WRMSSE) | Validación 2015 | Test 2016 |
|-----------------|-----------------|-----------|
| TFT A (ensamble) | 0,7363 | 0,7068 |
| TFT B (ensamble) | 0,9391 | 0,8793 |
| LightGBM A tweedie | 0,6540 | 0,6461 |
| LightGBM B tweedie | 0,6644 | 0,6744 |
| SeasonalNaive | 1,0190 | 0,9845 |

a. **Validación** (`make tft` = `run_pipeline.sh tft` = `scripts/server/run_tft.sh
   val`): cola B s1–s3 y luego A s1–s3, 1 proceso por GPU con
   `CUDA_VISIBLE_DEVICES`, ensambles `--ensemble`, check-only y `run_dl gate`.
   Paralelismo limitado por la RAM del contenedor (128 GB): `MAX_PARALLEL`=3
   en val (~37,5 GB/proceso) y 2 en test (~50 GB/proceso estimados), no 4 GPU.
   `GPU_IDS="0 1 3"` elige qué GPU físicas usar (excluir una ocupada, H-22).
b. **[GATE CRÍTICO]:** WRMSSE_val(ens. B) < WRMSSE_val(ens. A) sobre las 13
   ventanas de 2015; escribe `results/dl_results.csv`,
   `results/tft_gate_val.json` y `results/bootstrap_tft_val.json`. Sale con 0
   aunque NO CUMPLA (tratamiento D-24, pendiente de validación del director);
   el test no se lanza solo.
c. **Test único 2016 (D-21)** (`make tft-test`; `all` no lo incluye): TFT
   reajustado hasta 2015-12-31, 5 `test_windows()`, `--allow-test`; LightGBM
   A/B reentrenados sin early stopping con los árboles del booster de
   validación; SeasonalNaive. Centinela `results/test_results.csv` (se
   necesita `--force`/`FORCE=1` para repetir). H₁ en
   `results/bootstrap_tft_test.json`.
d. **Coste:** val ≈ ≤3 h de pared (2 tandas), test ≈ ≤4,2 h (3 tandas), cota
   con el peor caso de B (H-21). **Pendiente:** smoke del TFT en test en el
   servidor antes de la cola (`--max-steps 5`, ver `docs/SERVIDOR.md`).

**Infraestructura.** Etapas `tft` y `tft-test` en
`scripts/server/run_pipeline.sh` y targets make `tft-dev`, `tft-tune`, `tft`,
`tft-test`, `tft-check`; `src/models/run_dl.py` como orquestador
(`results/dl_results.csv`) y `src/models/run_test_baselines.py` para los
baselines en test. En el servidor: reinstalar torch
con CUDA según `environment.yml` (`setup_env.sh` imprime el comando si
detecta GPU) y verificar `torch.cuda.is_available()` (esperado:
`True NVIDIA H200`). `pack_results.sh` empaqueta
`data/processed/forecasts/` (H-18) y los modelos/pronósticos TFT
(`PACK_MODELS=0` los omite). Cualquier
cambio de covariables (p. ej. solo `_yoy`) se declara antes de ver
resultados de TFT y se justifica por H-16 (D-24).

### Próximos pasos antes de S5 (propuesta, 2026-10-10)

1. **[HECHO 2026-10-10, H-24]** **Diagnóstico de la hipótesis de H-22** (desplazamiento de distribución de
   la macro): rango de las covariables FRED en 2015–16 frente al de
   entrenamiento y sesgo medio (pronóstico − real) por nivel, A y B, en
   validación y test. Solo lectura de artefactos existentes; no cambia
   resultados ni hiperparámetros. Resultado: hipótesis parcialmente apoyada
   en validación (TFT) y no sostenida en test; mecanismo abierto (H-24).
2. **[HECHO 2026-10-10; reescritos el mismo día] Notebooks ejecutables en
   el servidor (D-29 revisada).** `04`, `05` y `06` son **autocontenidos
   sobre el subset dev `FOODS_3`**: cada celda escribe el proceso que hacen los
   `.py` con el M5 completo (ETL desde `data/raw/`, rezago macro D-15,
   features, splits, modelos, WRMSSE de 12 niveles, gate, bootstrap D-25 y
   test único), sin importar `src.data/features/models/evaluation`; solo leen
   constantes de `src/config.py`. Una celda final opcional (`NB_CROSSCHECK=1`)
   contrasta cifras clave con `src/`. Salidas en `results/notebooks_dev/`.
   Decisiones dev: WRMSSE sobre la jerarquía de `FOODS_3` (pesos que suman 1
   por nivel; no comparable en nivel con el 0,2847 previo, que usaba pesos
   del M5 completo), early stopping de LightGBM con holdout de los últimos
   56 días de train (H-15), TFT con los HP de H-21 y 600 pasos, predicción con
   historial ≥ `input_size` (H-25). `04b` sigue leyendo los artefactos del
   run full y sirve de contraste.
   - `04_baseline_experiments.ipynb`: dato crudo → SeasonalNaive, LightGBM
     A/B/C, selección filtro MI (Config. C), gate S3, bootstrap y test.
   - `05_dl_experiments.ipynb`: dataset Nixtla A/B, mini-HPO con Optuna, TFT
     A/B × 3 semillas en validación y test, gate y H₁.
   - `06_macro_shift_diagnostic.ipynb`: rangos macro (reproduce H-24) y sesgo
     por nivel sobre los pronósticos de `04`/`05`.
3. **[HECHO 2026-10-11, H-26]** Ejecutados `04` → `05` → `06` (y `04b`) en
   el servidor y commiteados con salidas (`c3db8b3`). Sin errores; todos los
   asserts pasan. Resultado: el daño de la macro al TFT se reproduce en dev
   (val +26,6% frente a +27,5% en full; test +3,3% frente a +24,4%; Δ>0 en
   los 12 niveles, concentrado en L1–L9); en LightGBM la macro desplaza el
   nivel hacia abajo en las 18 ventanas, lo que explica su inversión val →
   test. El sesgo común de nivel no basta para explicar el daño al TFT
   (mecanismo abierto, H-24).
4. **[HECHO 2026-10-11] H-25 confirmado** con los logs (`input_size=168` en
   el modelo) y el código de los commits de los runs (`predict_windows` con
   112 por defecto); `neuralforecast` rellena con ceros los 56 días que faltan
   (el escalado `robust` no se contamina: usa la máscara).
5. **Pendiente:** validación del director (D-24/H-22/H-23/H-24/H-25/H-26).
   *(Actualización 2026-10-14: el análisis de sensibilidad de H-25 se hizo en
   val y test (H-28, D-31) y `predict_windows` se corrigió en `src/`; S5 ya
   está ejecutado.)*

---

## 16 bis. S5 — Reconciliación jerárquica (D-30, 2026-10-11; ejecutada el 2026-10-12, H-27/H-28)

**Punto de partida.** El evaluador del WRMSSE agrega la hoja (L12) a los 12
niveles, así que **todos los WRMSSE de S3/S4 son bottom-up por construcción**.
Para comparar estrategias hacen falta pronósticos base propios en los nodos
agregados.

**Diseño (preregistrado en D-30; decisiones del usuario del 2026-10-11,
pendiente de validación del director):**

| Elemento | Elección |
|---|---|
| Base de la hoja (L12) | Pronósticos oficiales de S3/S4, sin reentrenar: TFT A/B (ensambles) y LightGBM A/B tweedie |
| Base de L1–L11 (12.350 nodos) | AutoETS (`statsforecast`, `season_length=7`) por nodo y origen sobre `[2012-02-01, T]`, h = 28, recortado a ≥ 0; **sin macro y común a A y B** |
| Estrategias | Base (incoherente, referencia), BU (= oficial, assert), TD `forecast_proportions` sobre el árbol estricto L1→L2→L3→L8→L9→L12, TD_avg (`average_proportions`, 365 días; igual para todos los modelos), MinT-OLS y MinT-WLS (`wls_struct`) con `MinTraceSparse` + 2 pasos de refinamiento numérico |
| Excluidos | `wls_var`/`mint_shrink` (requieren residuos in-sample de la hoja que TFT/LightGBM no producen; `mint_shrink` además una covarianza densa de ~14,7 GB) |
| Evaluación | WRMSSE de 12 niveles (D-20); bootstrap pareado (D-25): estrategia vs BU por modelo y A vs B por familia bajo cada estrategia |
| Selección | Menor WRMSSE de validación 2015 por modelo |
| Test | **Una sola evaluación** de todas las combinaciones con centinela `results/reconciliation_test.csv`; secundaria, **no sustituye a H₁** (H-23) |

**Qué se pregunta.** El daño de la macro se concentra en L1–L9
(H-22/H-23/H-26). ¿Una reconciliación con bases agregadas comunes y sin macro
reduce la brecha A/B (el daño estaría en la coherencia agregada) o no la
corrige?

**Artefactos de código (2026-10-11):**

- `src/reconciliation/base_ets.py`
- `src/reconciliation/hierarchical_reconciliation.py`
- `tests/test_reconciliation.py` (33 tests)
- `scripts/server/run_reconcile.sh`
- targets `make reconcile*` (§14)
- `notebooks/07_reconciliation.ipynb` (autocontenido sobre `FOODS_3`)
- `src/models/tft_repredict.py` + `scripts/server/run_h25.sh` (sensibilidad
  H-25; **no** corrige `run_experiment`; la corrección se aplica bajo D-31)

**Humo dev (no reportable):** BU de LightGBM ≈ 0,61–0,63 frente a ≈ 0,77–0,87
de Base/TD/MinT con 2 ventanas. Las bases AutoETS agregadas parecen peores que
la agregación de la hoja, así que es posible que la reconciliación no mejore a
BU. El resultado real lo dará el run full.

**Pasos, en orden (estado al 2026-10-14):**

1. **[HECHO 2026-10-12]** En el servidor: `make reconcile` (2.677 s en total;
   AutoETS 1.785 s) y `make reconcile-check` (rc = 0).
2. **[HECHO]** Revisado `results/reconciliation_val.csv`: la regla preregistrada
   elige BU para LightGBM A/B y TFT A, y MinT-WLS para TFT B.
3. **[HECHO 2026-10-12]** `make reconcile-test` (una vez, 1.213 s; AutoETS 854 s).
   El centinela `results/reconciliation_test.csv` existe: **no volver a correrlo**.
4. **[HECHO]** Notebook 07 ejecutado en el servidor (BU reproduce 04/05, |Δ|
   máx. 4,9e-07; misma selección en validación).
5. **[HECHO]** `make server-pack` e importación en local.
6. **[HECHO 2026-10-13]** Resultados registrados como H-27 (reconciliación) y
   H-28 (sensibilidad H-25 en validación); este documento, el README y
   `docs/INFORME_AVANCE_DIRECTOR.md` actualizados.
7. **[HECHO 2026-10-14]** (D-31, decidido por el usuario; validación del
   director pendiente) `make tft-h25-test` corrido una sola vez en el
   servidor (commit `9759b0b`); resultado en H-28 (Test 2016). Lectura
   preregistrada de D-31 punto 3: IC enteramente positivo, el rechazo de H₁ es
   robusto al defecto. La corrección de `predict_windows` en `src/` está
   aplicada (commit `9759b0b`; 696 tests, 83,47%; solo runs futuros).

**Resultados (H-27, WRMSSE de 12 niveles):**

| Modelo | Val BU | Val mejor | Test BU | Test mejor |
|---|---:|---|---:|---|
| LightGBM A | **0,6539** | BU | **0,6461** | BU |
| LightGBM B | **0,6657** | BU | **0,6744** | BU |
| TFT A | **0,7362** | BU | **0,7068** | BU |
| TFT B | 0,9391 | MinT-WLS 0,8187 (−12,8%) | 0,8793 | MinT-WLS 0,7507 (−14,6%) |

- Frente a BU, ninguna estrategia mejora a LightGBM ni a TFT A (todas peores
  con IC enteramente positivo): las bases AutoETS agregadas son mucho peores
  que la suma de la hoja (L1 de LightGBM A en val: 0,775 frente a 0,396). MinT-WLS
  solo mejora L10–L12 (−3,1% de media en LightGBM A, val).
- Brecha A/B del TFT bajo reconciliación: +27,55% (BU) → +0,02% (TD) / +0,29%
  (MinT-OLS) / +0,93% (MinT-WLS) en val; +24,41% → +0,83% con MinT-WLS en test.
  La reconciliación **sustituye** los agregados de B, no los corrige: TFT B
  con MinT-WLS sigue peor que TFT A con BU (+11,2% val, +6,2% test; cifras
  descriptivas, sin bootstrap preregistrado). El veredicto de H₁ (H-23) no cambia.
- **Sensibilidad H-25 (H-28, val y test):** repredecir con `input_size=168`
  baja la brecha del TFT de +27,5% a +11,2% en val (IC 95% [+0,069; +0,095];
  H-25 explica ~60%; A −0,9%, B −13,6%) y de +24,4% a +6,3% en test (IC 95%
  [+0,036; +0,047], d_z 0,23; ~76% explicada; WRMSSE A 0,6567 frente a 0,7068
  oficial, B 0,6983 frente a 0,8793; A −7,1%, B −20,6%). B sigue peor con IC
  enteramente positivo en ambos: el rechazo de H₁ es robusto al defecto
  (D-31), pero la magnitud del +24,4% no.
- Limitaciones: bases agregadas solo AutoETS; `wls_var`/`mint_shrink`
  excluidos; los pronósticos del TFT usados en H-27 son los oficiales (112
  días de historia).

---

## 17. Glosario

| Término | Definición en este proyecto |
|---------|------------------------------|
| **WRMSSE** | Métrica oficial del M5, ponderada por volumen de ventas. Objetivo de H₁. Implementada desde cero en S3 (`src/evaluation/metrics.py`); la escala se calcula desde la primera venta no nula, no desde `is_active` — ver H-11 |
| **RMSSE** | Versión sin ponderar; el denominador escala por el MAE del training set |
| **Look-ahead bias** | Información del futuro filtrada al modelo. Mitigado en `align.py` (macro, D-02), en `temporal.py` (endógeno, D-12) y, a nivel de disponibilidad a horizonte de pronóstico, en `dataset.py::apply_macro_model_lag` (H-09/D-15) |
| **Capa base / silver** | `feature_store/` — datos unidos y validados, sin features derivados (39 columnas tras el retiro de Census, D-22; 42 con Census hasta el 25-sep-2026) |
| **Capa gold** | `features_final/` — S2: lags, rolling, calendario, banderas, macro derivada (123 columnas tras D-22, antes 132) — ver D-11 |
| **Procedencia (`source_month`)** | Mes del que proviene cada dato macro. Hace auditable la ausencia de fuga. `apply_macro_model_lag` (S3) la actualiza al rezago de modelado sin tocar `features_final/` |
| **Contrato de datos** | Esquema pandera que un artefacto debe cumplir para escribirse |
| **`expect_full`** | Si se exige el conteo exacto del M5 (30.490 × 1.941). Ver D-10 |
| **Subset dev** | `FOODS_3` — 15,9 M filas para iterar rápido. Contingencia R06. Confirmado en disco en S2 (ver H-06) para las tres capas (`m5_long_dev`, `feature_store_dev`, `features_final_dev`); en S3, los resultados baseline en dev (`baseline_results_dev.csv`) no son comparables con la literatura del M5 |
| **Idempotente** | Reejecutar no reconstruye si el artefacto existe y es íntegro |
| **SNAP** | Programa de asistencia alimentaria de EE.UU.; correlaciona con picos en FOODS |
| **MinT** | Minimum Trace, reconciliación jerárquica óptima (Wickramasuriya et al., 2019) |
| **Gate bloqueante** | Condición que debe cumplirse para avanzar de sprint. El [GATE] de S3 (`WRMSSE_val(B,tweedie) < WRMSSE_val(A,tweedie)`) CUMPLE sobre dev pero **NO CUMPLE sobre el M5 completo** (0,664427 vs. 0,653950); un resultado negativo es válido y publicable (riesgo R04), nunca un error — ver H-16 y D-24 |
| **Familia H1 / H28** | Etiqueta de un `FeatureSpec` de `sales`: H1 (offset=1, un paso) o H28 (offset=28, seguro para pronóstico directo a h=28) — ver D-12 |
| **Familia `known`** | Etiqueta de un `FeatureSpec` macro derivado (`_z`/`_yoy`): exime de `assert_horizon_safe` porque es causal respecto de `t` (D-02), pero **no** garantiza disponibilidad en el origen `T` de un pronóstico directo a h=28 — esa garantía adicional la añade `apply_macro_model_lag` (H-09), fuera del registro de S2 |
| **`is_active`** | Bandera de régimen: filas posteriores a que el ítem tuviera `sell_price` publicado en esa tienda. Solo para excluir filas de entrenamiento, nunca en validación/test — ver D-13/D-17. **No** coincide con el denominador oficial del WRMSSE (activa antes de la primera venta en el 64% de las series) — ver H-11 |
| **Config. A/B/C** | Tratamientos macro del §4.4 del plan: A sin macro (36 columnas), B con el vector completo (76 columnas, antes 82 con Census — D-22), C con el top-K por MI (`MACRO_TOP_K=10`, obtiene 2 covariables → 40 columnas — ver H-08). Tamaños verificados en `resolve_feature_columns` (S3). Tras D-23, Config. C se mantiene solo para LightGBM (evidencia de RQ3); S4 (TFT) compara únicamente A vs. B |
| **n efectivo (MI/CCF)** | 48 meses, no las 59,2 M filas del feature store — las macro son nacionales y mensuales. Ver H-07 |
| **Rezago macro de modelado** | `MACRO_MODEL_LAG_MONTHS = 2` (S3), aplicado en `dataset.py::apply_macro_model_lag` al ensamblar el dataset de un modelo — corrige que el rezago de alineación de 1 mes (`FRED_ALIGN_LAG_MONTHS`, D-02) sea causal respecto de `t` pero no esté disponible en el origen `T` de un pronóstico directo a h=28. Ver H-09/D-15 |
| **`MODEL_TRAIN_START_EFFECTIVE`** | `"2012-02-01"` (S3): máximo de los dos warm-ups de entrenamiento (`sales_lag_365`, D-14, y la macro `_yoy` bajo el rezago de modelado, H-09). Es el origen real de entrenamiento de A/B/C, no `MODEL_TRAIN_START` (2012-01-29) — ver D-16 |
| **Scope (`wrmsse_weights.parquet`)** | `"validation"` o `"test"` (columna del artefacto, S3): dos conjuntos de escalas/pesos del WRMSSE calculados sobre distintos `train_end` (2014-12-31 / 2015-12-31), persistidos juntos para que S4/S5 no los re-deriven — ver D-20 |

---

## 18. Historial de commits relevantes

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
| `63fef92` | S1 | Cierre de sprint y documentación de estado |
| `b9863fb` | S2 (Fase 0) | `fix(S1)`: bug de `etl_census.py` (`time` en `get`) + categorías MARTS alineadas al M5 (H-05, cierra H-02) |
| `fc98e70` | S2 | `feat(S2)`: capa gold `features_final/` completa — `src/features/` (temporal, registry, calendar, flags, scaling, macro_selection, build_features, catalog), 336 tests, Makefile, notebooks 02/03, docs |
| `1ea18d3` | S3 | `feat(S3)`: WRMSSE (`src/evaluation/`) y modelos baseline (`src/models/`), `wrmsse_weights.parquet` |
| `e718a2f` | S3 (scope) | `refactor(scope)`: ajuste de alcance — D-22 (retiro de Census), D-23 (S3 a `SeasonalNaive` + LightGBM, S4 a TFT A vs B), H-14, `docs/SERVIDOR.md`, `scripts/server/` |
| `d4121df` | S3 | `feat(S3)`: resultados baseline del servidor universitario (`baseline_results.csv`, `baseline_metrics.json`, `shap_baseline_lgbm.csv`) |
| `c054615` | S3 | `feat(S3)`: bootstrap pareado del WRMSSE (D-25) y corrección de H-18/H-19 |
| `579cf9c` | S3 | `docs(S3)`: resultado del run completo, bootstrap, H-15..H-19, D-24..D-26 y plan de S4 |
| `73ccb35` | S4 | `feat(S4)`: dataset y entrenamiento del TFT Config. A/B (Fases 1–2, D-26) |
| `c3303d4` | S4 | `docs(S4)`: benchmark del TFT en la H200 (H-20) y ajustes de coste (D-27); precedido por `b2f4fbc` y `51ccdbd` (lotes de inferencia, TF32, timer de validación) |
| `a92dfb0`, `f50b694`, `6f0b0fb` | S4 | Fase 4: `tune_tft.py` (Optuna, 4 workers, journal) y modo `--fit-only`; `windows_batch_size` fijo en 1.024 (D-27); sanity check de Lightning desactivado |
| `8caf1b1` | S4 | `results(S4)`: HPO del TFT (Fase 4) — mejores parámetros, trials y figuras (H-21) |
| `8086407` | — | `fix(build)`: `setuptools.build_meta` como build-backend |
| `facc77c` | S4 | `feat(S4)`: Fase 5 — cola TFT multi-GPU (`run_tft.sh`), [GATE CRÍTICO] y evaluación única en test (D-28); análisis del HPO (H-21) |
| `cd4253d` | S4 | `results(S4)`: Fase 5 validación — TFT A/B × 3 semillas, [GATE CRÍTICO] y bootstrap |
| `c35520c` | S4 | `docs(S4)`: H-22 — [GATE CRÍTICO] NO CUMPLE en validación (B +27,5%); `GPU_IDS` en `run_tft.sh` |
| `7754cb7` | S4 | `results(S4)`: Fase 5 test 2016 — TFT A/B × 3 semillas, LightGBM y SeasonalNaive en test, bootstrap H₁ |
| `7e973e5` | S4 | `docs(S4)`: H-23 — H₁ rechazada en test 2016 (TFT B +24,4%); fix del texto `_METHOD` del bootstrap; cierre técnico de S4 |
| `0e25eaf` | S4 | `results(S4)`: bootstrap LightGBM A vs B en test 2016 (análisis secundario) (**HEAD a la fecha de esta actualización**) |

**Cierre de S2 (2026-09-13):** el fix de Census (H-05) y el resto de S2 quedaron
en dos commits separados, tal como preveía el plan de sprint
(`fix(S1)` para la Fase 0 de corrección + `feat(S2)` para el resto):
`b9863fb` y `fc98e70`.

**S3 (15-sep-2026), commit `1ea18d3`:**
`src/evaluation/` (hierarchy, metrics, tracking), `src/models/` (splits,
dataset, baseline_stats, baseline_lgbm, run_baselines),
`results/wrmsse_weights.parquet`, 554 tests (531 tras el retiro de Census).

**Ajuste de alcance (26-sep-2026), commit `e718a2f`:** retiro completo de Census Bureau/MARTS (D-22),
reducción del catálogo de baselines de S3 a `SeasonalNaive` + LightGBM y de
S4 a TFT Config. A vs. B únicamente (D-23), y un bug fix del Makefile en
`baselines-all`/`shap-analysis` (H-14). Efectos: `feature_store/` 42→39
columnas, `features_final/` 132→123, Config. B 82→76, `RUN_MATRIX` 12→6
runs, tests 554→531 (81,89%→81,58% cobertura). Se añadió además
`docs/SERVIDOR.md` y los scripts `scripts/server/` para correr el pipeline
completo en un servidor de la universidad. Ver la sección "Ajuste de
alcance (2026-09-26)" al inicio de este documento y D-22/D-23/H-14 en
`DECISIONS.md`.

**Resultados del servidor (2026-10-03), commit `d4121df`:** run completo de
S3 sobre el M5 (`results/baseline_results.csv`, `baseline_metrics.json`,
`shap_baseline_lgbm.csv`); [GATE] NO CUMPLE (null finding, R04). Nuevos
hallazgos H-15 a H-18 y decisiones propuestas D-24 a D-26 en `DECISIONS.md`
(pendientes de validación del director). Ver §11.

**S4 (4 y 5-oct-2026):** el bootstrap pareado, la resolución de H-18/H-19 y
la actualización de `docs/` y `scripts/` del 3 y 4-oct quedaron recogidos en
`c054615` y `579cf9c`. Los commits de S4 cubren las Fases 1–4 (TFT, benchmark
H-20, HPO H-21). La implementación de la Fase 5 (D-28) quedó en `facc77c` (638 tests,
cobertura 83,28%) y la validación en `cd4253d`. H-23, el fix del
texto `_METHOD` de `src/evaluation/bootstrap.py` y la actualización de
README, `SERVIDOR.md` e informe del director quedaron en `7e973e5`, y el
bootstrap de LightGBM en test en `0e25eaf`. **Pendiente de commit
(10-oct):** esta actualización de docs (H-23 con el bootstrap LightGBM,
`PROJECT_REFERENCE`, troubleshooting de `SERVIDOR.md`, README e informe del
director) y el plan de notebooks 05/06.

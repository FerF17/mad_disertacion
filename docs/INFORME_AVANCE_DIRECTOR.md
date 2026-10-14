# Marco de Predicción Jerárquica de Demanda con Integración de Variables Macroeconómicas Exógenas

**Informe de avance — Disertación de Maestría en Ciencia de Datos**

| | |
|---|---|
| Tesista | Fernando Escobar |
| Director de tesis | Alejandro Proaño |
| Programa | Maestría en Ciencia de Datos, USFQ |
| Fecha de informe | 4 de octubre de 2026, con actualizaciones hasta el 13-oct-2026 (S5 ejecutado, ver las notas de actualización; actualiza el informe del 26 de septiembre de 2026 con el run completo de S3 sobre el M5 y el bootstrap pareado — ver "Novedades", debajo; el ajuste de alcance de S3/S4 y el retiro de US Census Bureau del 26-sep siguen vigentes) |

---

> **Actualización (8-oct-2026):** S4 quedó técnicamente cerrado. En la
> evaluación única sobre test 2016 (D-21) la Config. B (con macro) empeora al
> TFT un 24,4% (WRMSSE ensamble 0,8793 frente a 0,7068; IC 95% [+0,156;
> +0,190]): H₁ se rechaza, y el resultado repite el de validación (+27,5%,
> H-22). LightGBM A tweedie (0,6461) es el mejor modelo en test. Detalle en
> H-23 de `DECISIONS.md`; requiere su validación (D-24 aplicado a S4).
>
> **Actualización (10-oct-2026):** como análisis secundario (no preregistrado),
> el bootstrap pareado de LightGBM A vs B en test confirma que la macro también
> empeora al baseline: B tweedie +4,39% (IC 95% [+0,022; +0,036]) y B
> regression +2,50% (IC [+0,012; +0,021]), ambos significativos pero de efecto
> pequeño (d_z < 0,05 frente a 0,41 del TFT); en validación ninguno lo era.
> Antes de S5 quedan: (a) un diagnóstico de la hipótesis de H-22 (rango macro
> 2015–16 frente a entrenamiento y sesgo medio por nivel), (b) notebooks
> reproducibles (`05_dl_experiments`, `06_macro_shift_diagnostic`) ejecutados
> en el servidor para seguir el proceso visualmente, y (c) su validación de
> D-24/H-22/H-23.
>
> **Actualización (11-oct-2026):** los tres pendientes previos están hechos.
>
> (a) **Diagnóstico de H-22 (H-24).** El desplazamiento de la macro en
> 2015–16 es masivo, pero el sesgo común de nivel no basta para explicar el
> daño al TFT.
>
> (b) **Notebooks 04/05/06 (H-26).** Son autocontenidos sobre `FOODS_3` y se
> ejecutaron en el servidor. Reproducen el resultado central con una
> implementación independiente: la macro empeora al TFT en validación
> (+26,6%, frente a +27,5% en el M5 completo) y en test (+3,3%, IC 95%
> enteramente positivo). El daño se concentra en los niveles agregados.
>
> (c) **Defecto de implementación (H-25).** El TFT del run completo predijo
> con 112 días de historia, aunque el modelo usa 168; `neuralforecast` rellenó
> con ceros los 56 días restantes. Afecta por igual a A y B, y en dev no
> explica la brecha de validación. Hay preparado un análisis de sensibilidad
> que vuelve a predecir desde los modelos guardados, sin reentrenar, y
> requería su aprobación para aplicarlo al test (decidido y ejecutado después:
> ver D-31 y el resultado 4 más abajo).
>
> **S5 (reconciliación jerárquica).** Arrancó el 11-oct con un diseño
> preregistrado antes de ver resultados (D-30), que somete a su validación:
>
> - Los WRMSSE de S3/S4 eran, por construcción, bottom-up.
> - En la hoja se reconcilian los pronósticos oficiales del TFT A/B y
>   LightGBM A/B.
> - En los 12.350 nodos agregados se usan AutoETS comunes a A y B, sin macro.
> - Se comparan Base, Bottom-up, Top-down (sobre un árbol estricto, porque la
>   jerarquía del M5 es agrupada) y MinT-OLS/WLS.
> - La estrategia se elige en validación, y el test se evalúa una sola vez,
>   con centinela propio y como análisis secundario que no sustituye a H₁.
>
> El código está listo y probado (694 tests, 83,45% de cobertura el 11-oct; 696 y 83,47% desde el 14-oct). El cómputo
> se ejecutó en el servidor el 12-oct (ver la actualización del 13-oct).

> **Actualización (13-oct-2026): S5 ejecutado en el servidor.**
>
> **Qué se corrió (12-oct, commit `37c90cb`).** (i) `make reconcile`
> (validación, 2.677 s) y `make reconcile-test` (una sola vez, 1.213 s) con el
> diseño preregistrado en D-30; BU reproduce el WRMSSE de los parquets
> oficiales en los 4 modelos y los 2 splits (diferencia < 1e-9). (ii) El
> notebook 07 sobre `FOODS_3`. (iii) La sensibilidad de H-25 en
> validación (`make tft-h25`): los 12 TFT guardados se volvieron a predecir
> con `input_size=168`, sin reentrenar. El centinela de test de S5 existe: el
> test de S5 está consumido. (iv) **14-oct, commit `9759b0b`:** la misma
> sensibilidad en test (`make tft-h25-test`, una sola vez, bajo D-31; centinela
> `results/h25_sensitivity_test.csv` creado). Detalle en H-27 y H-28 de
> `DECISIONS.md`.
>
> **Resultado 1: BU gana en tres de los cuatro modelos.** WRMSSE de 12
> niveles (M5 completo):
>
> | Modelo | Split | Base | **BU** | TD | TD_avg | MinT-OLS | MinT-WLS |
> |---|---|---:|---:|---:|---:|---:|---:|
> | LightGBM A | val | 0,8507 | **0,6539** | 0,8575 | 0,9360 | 0,8404 | 0,7974 |
> | LightGBM B | val | 0,8507 | **0,6657** | 0,8566 | 0,9360 | 0,8419 | 0,8015 |
> | TFT A | val | 0,8491 | **0,7362** | 0,8482 | 0,9360 | 0,8406 | 0,8112 |
> | TFT B | val | 0,8499 | 0,9391 | 0,8483 | 0,9360 | 0,8431 | **0,8187** |
> | LightGBM A | test | 0,7841 | **0,6461** | 0,7810 | 0,8138 | 0,7717 | 0,7402 |
> | LightGBM B | test | 0,7844 | **0,6744** | 0,7815 | 0,8138 | 0,7725 | 0,7433 |
> | TFT A | test | 0,7826 | **0,7068** | 0,7743 | 0,8138 | 0,7730 | 0,7445 |
> | TFT B | test | 0,7835 | 0,8793 | 0,7755 | 0,8138 | 0,7740 | **0,7507** |
>
> La regla preregistrada (menor WRMSSE en validación) elige BU para LightGBM
> A/B y TFT A, y MinT-WLS para TFT B (−12,8% frente a su BU, IC 95%
> [−0,146; −0,095]). En test el orden se mantiene (TFT B con MinT-WLS −14,6%).
> Frente a BU, ninguna estrategia mejora a LightGBM ni a TFT A: todas empeoran
> con IC enteramente positivo. La causa es que las bases AutoETS agregadas son
> mucho peores que la suma de la hoja (L1 de LightGBM A en validación: 0,775
> con AutoETS frente a 0,396 con BU). MinT-WLS sí mejora L10–L12 (−3,1% de
> media en LightGBM A), es decir, la información útil fluye de los agregados
> hacia los SKU y no al revés. TFT B es el único caso en que reconciliar
> ayuda, porque su BU es malo en los agregados.
>
> **Resultado 2: la brecha A/B del TFT desaparece al reconciliar, pero
> sustituyendo, no corrigiendo.** Δ% de B frente a A:
>
> | Δ% B − A | Base | BU | TD | MinT-OLS | MinT-WLS |
> |---|---:|---:|---:|---:|---:|
> | TFT val | +0,09 | **+27,55** | +0,02 | +0,29 | +0,93 |
> | TFT test | +0,11 | **+24,41** | +0,16 | +0,12 | +0,83 |
> | LightGBM val | −0,01 | +1,80 | −0,10 | +0,18 | +0,51 |
> | LightGBM test | +0,03 | +4,39 | +0,07 | +0,10 | +0,42 |
>
> Con L1–L9 comunes a A y B (las mismas bases AutoETS) la brecha del TFT baja
> de +27,5% a menos del 1%: el daño de la macro vive en los agregados que
> salen de la suma de la hoja de B, no en la hoja (L12: 0,8068 frente a 0,8161
> en validación, +1,2%). Pero TFT B reconciliado con MinT-WLS (0,8187 val /
> 0,7507 test) sigue peor que TFT A con BU (0,7362 / 0,7068); eligiendo la
> mejor estrategia de cada brazo, B queda +11,2% peor en validación y +6,2% en
> test (cifras descriptivas, sin bootstrap preregistrado). B no es mejor que A
> de forma relevante en ninguna estrategia.
>
> **Resultado 3: sensibilidad de H-25 en validación.** Repredecir con 168 días
> (WRMSSE del ensamble TFT):
>
> | WRMSSE val | Oficial (112 d) | Repredicho (168 d) | Cambio |
> |---|---:|---:|---:|
> | TFT A | 0,7362 | 0,7298 | −0,9% |
> | TFT B | 0,9391 | 0,8117 | −13,6% |
> | Brecha B − A | +0,2028 (+27,5%) | +0,0819 (+11,2%) | IC 95% [+0,069; +0,095] |
>
> El relleno con ceros dañaba mucho más a B que a A (las 40 columnas macro,
> casi constantes en 112 días, quedan fuera de rango tras el escalado), lo
> que es coherente con el mecanismo propuesto en H-25. H-25 explica cerca del
> 60% de la brecha de validación, pero B sigue siendo peor que A con IC
> enteramente positivo. Esto corrige la lectura de H-26 para el M5 completo
> (en dev, con la historia corregida, la brecha era +26,6%).
>
> **Resultado 4: sensibilidad de H-25 en test 2016 (ejecutada el 14-oct, una
> sola vez, D-31).** Con 168 días, ninguna serie tiene relleno en test:
>
> | WRMSSE test | Oficial (112 d) | Repredicho (168 d) | Cambio |
> |---|---:|---:|---:|
> | TFT A | 0,7068 | 0,6567 | −7,1% |
> | TFT B | 0,8793 | 0,6983 | −20,6% |
> | Brecha B − A | +0,1725 (+24,4%) | +0,0416 (+6,3%) | IC 95% [+0,036; +0,047] |
>
> d_z pasa de 0,41 a 0,23 y p = 1,000. H-25 explica ~76% de la brecha de test
> (~60% en validación). La brecha sigue concentrada en L1–L9 (+0,043–0,071
> frente a +0,004–0,014 en L10–L12). **Lectura preregistrada (D-31, punto 3):
> el IC de B − A queda enteramente positivo, así que el rechazo de H₁ es
> robusto al defecto.** Lo que no es robusto es la magnitud: el +24,4% de H-23
> queda en +6,3% sin el relleno, y así se reportará en la disertación.
> Efecto colateral descriptivo: TFT A repredicho queda a +1,6% de LightGBM A
> tweedie en test (0,6567 frente a 0,6461), no a +9,4%.
>
> **Conclusión.** (1) Con bases agregadas estadísticas (AutoETS), la
> reconciliación no mejora a modelos de ML globales entrenados en la hoja: su
> suma bottom-up ya es mejor en los agregados; MinT-WLS es la mejor estrategia
> coherente no trivial y la única que mejora sistemáticamente L10–L12. (2) La
> reconciliación no rescata el efecto de la macro: neutraliza la brecha A/B
> solo porque reemplaza los agregados de ambos brazos por los mismos. (3) El
> veredicto de H₁ (H-23) no cambia: B sigue peor que A, también tras corregir
> H-25 (en validación, +11,2%, y en test, +6,3%, ambos con IC enteramente
> positivo).
>
> **Limitaciones.** (a) Las bases agregadas son solo AutoETS (D-30); con
> bases de ML por nivel el resultado podría ser otro, pero queda fuera del
> alcance preregistrado. (b) `wls_var`/`mint_shrink` están excluidos (D-30,
> punto 3). (c) H-27 usa los pronósticos oficiales del TFT, con 112 días de
> historia. (d) La sensibilidad de H-25 se hizo en validación y en test (una
> sola vez, D-31), pero H-27 sigue usando los pronósticos oficiales. (e) El dev (`FOODS_3`, notebook 07) coincide con el full en el
> signo en validación (19 de 20 combinaciones) pero solo en 10 de 20 en test,
> la misma inversión dependiente del periodo de H-26. (f) El contraste
> "mejor estrategia de B frente a mejor de A" es descriptivo, y los 32
> contrastes A/B no llevan corrección por multiplicidad.
>
> **Decisiones sobre H-25 (D-31): tomadas por el usuario y ya ejecutadas;
> solicito su validación.** Sustituyen a las tres consultas que figuraban aquí:
>
> 1. La sensibilidad de H-25 en test se corrió **una sola vez** el 14-oct
>    (`make tft-h25-test`, centinela `results/h25_sensitivity_test.csv`).
> 2. `predict_windows` se corrigió en `src/` para futuros runs (commit
>    `9759b0b`; 696 tests, 83,47% de cobertura).
> 3. En la disertación, H-23 es el resultado principal de RQ1 y H-28 va como
>    robustez.
>
> Sigue pendiente su validación de D-24/H-22..H-28/D-30/D-31. La enmienda D-32
> ya fue aceptada por usted (13-oct).
>
> **D-31 en detalle (13-oct-2026).**
>
> - **Corrección del código.** `run_experiment` pasa a `predict_windows` el
>   `input_size` efectivo del modelo (168) en vez del defecto de 112, con un
>   test de regresión (aplicado en `9759b0b`). Solo afecta a runs futuros: los resultados oficiales de
>   H-22/H-23 se generaron con el defecto (commits `facc77c` en validación y
>   `cd4253d` en test) y no cambian.
> - **Sensibilidad en test, una sola vez**, con el mismo análisis que H-28
>   (WRMSSE por semilla y ensamble, Δ por nivel y bootstrap pareado A/B). Lo
>   que se leerá del resultado quedó fijado **antes** de verlo: el veredicto de
>   H₁ es el de H-23 y no cambia, porque es un análisis de robustez y no un
>   segundo test confirmatorio. Si el IC 95% de B − A es enteramente positivo,
>   el rechazo es robusto al defecto. Si contiene 0, se declara que el +24,4%
>   puede deberse en parte al defecto y su magnitud se reporta como no
>   robusta. Si B resulta mejor que A con IC enteramente negativo, se reporta
>   como contradicción explícita y como limitación principal, sin
>   reinterpretar H₁. **Resultado:** se dio el primer caso (IC [+0,036;
>   +0,047], enteramente positivo): el rechazo de H₁ es robusto al defecto y la
>   magnitud se reporta corregida (+6,3%).
> - **Presentación.** H-23 es el resultado principal de RQ1; H-28 (validación
>   y test) va en una subsección de robustez que declara el defecto, cómo se
>   detectó, cómo se cuantificó y su efecto en magnitud y signo.
>
> **Enmienda de alcance (D-32): se retira la API REST (S6) y, con ella,
> RQ2/H₂. ACEPTADA por el director el 13-oct-2026.** Fue decisión del usuario por calendario: S6
> debía cerrar hoy sin haber empezado y S7 (escritura, 14-oct a 3-nov) no
> admite más retraso. La API no aporta evidencia a RQ1 ni a la reconciliación,
> que son el núcleo de la disertación. Se aplica el mismo procedimiento que en
> D-22 (Census):
>
> - **Se retira:** el entregable (2) (API FastAPI con p95 < 200 ms, Docker y
>   locust), el sprint S6, la capa E5 Serving y la pregunta RQ2 con su
>   hipótesis H₂ (p95 < 200 ms y T_rep < 4 h). `src/api/` se eliminó y
>   `fastapi`, `uvicorn` y `locust` salen del entorno.
> - **Se mantiene:** la reproducibilidad como propiedad documentada (Makefile,
>   semillas fijas, tests con cobertura > 80%, artefactos versionados,
>   centinelas y los tiempos ya medidos en el servidor), no como hipótesis
>   contrastada. No se mide T_rep nuevo. "End-to-end" se lee como datos →
>   features → modelos → evaluación → reconciliación.
> - **Cronograma:** S5 (cerrado) → S7 (escritura) → S8 (defensa); S6 queda como
>   "Retirado (D-32)" sin renumerar.
> - **Limitación a declarar:** no se evalúa la viabilidad operativa de
>   inferencia en producción; queda como trabajo futuro.

## Novedades (4-oct-2026): bootstrap pareado, reproducibilidad y GPU

**Bootstrap pareado ejecutado (D-25).** Apliqué el bootstrap pareado
(B=1.000 réplicas, semilla 42, remuestreo de series estratificado por los 12
niveles, mismos índices para ambos modelos) a LightGBM en validación 2015
sobre los pronósticos del run completo (`results/bootstrap_lgbm_val.json`,
`make bootstrap-lgbm`). Δ = WRMSSE(tratamiento) − WRMSSE(A); el p-valor es
unilateral para H₁ (tratamiento < A):

| Comparación | Δ | Δ% | IC 95% | p (1 cola) |
|---|---:|---:|---|---:|
| A vs B (tweedie) | +0,01176 | +1,80% | [−0,00280; +0,02536] | 0,950 |
| A vs C (tweedie) | +0,01585 | +2,42% | [+0,00094; +0,03024] | 0,979 |
| A vs B (regression) | −0,00721 | −1,05% | [−0,01811; +0,00355] | 0,102 |

**Lectura:** ninguna comparación muestra una mejora significativa de la macro.
B/tweedie no se distingue de A (el IC contiene 0); C/tweedie es
significativamente **peor** que A (IC enteramente positivo); con regression B
mejora −1,05% pero sin significancia. **Limitación que declaro:** los niveles
agregados tienen pocas series (L1 una sola, L2 y L4 tres), así que su
contribución es casi constante entre réplicas y el IC refleja sobre todo la
incertidumbre de los niveles con muchas series, no la de los agregados, donde
se concentra la diferencia. Tampoco remuestreo por ventanas temporales
(decisión de alcance). Cabe notar que el B/tweedie del bootstrap es el
reentrenamiento de SHAP (0,665709), no el de la tabla de abajo (0,664427);
la discrepancia queda registrada en el JSON.

**Un hallazgo de reproducibilidad (H-19), en lenguaje claro.** Al correr el
bootstrap noté que el análisis SHAP no solo calculaba la importancia de las
variables: **reentrenaba el modelo B y sobrescribía el original**, y el
reentrenamiento no dio exactamente el mismo resultado (0,665709 frente a
0,664427). La variabilidad entre dos ejecuciones idénticas es de ~0,0013
(0,19%), un orden de magnitud menor que la diferencia A–B (~0,011) pero no
despreciable. Ya lo corregí: `make shap-analysis` ahora carga el modelo
existente sin reentrenar ni sobrescribir nada, los parámetros de LightGBM son
deterministas, y los pronósticos por serie ahora viajan en el tarball del
servidor y dev/full ya no se pisan (H-18). Consecuencia a declarar: un nuevo
run no reproducirá bit a bit el CSV actual; el CSV del 3-oct sigue siendo el
resultado oficial de S3. Esa variabilidad refuerza correr ≥3 semillas por
configuración en el TFT. Los tests pasaron de 531 a 547 (81,38% de
cobertura).

**GPU confirmada.** El servidor universitario tiene una **NVIDIA H200 (141 GB
HBM3e)**: el riesgo R03 (sin GPU para Deep Learning) queda mitigado. Para S4
solo falta reinstalar torch con CUDA y verificar `torch.cuda.is_available()`.

---

## Novedades (3-oct-2026): resultado definitivo de S3

Ejecuté el run baseline completo (M5 entero, 30.490 series, 13 orígenes de
validación 2015) en el servidor universitario (commit `e718a2f`,
`run_pipeline.sh all`); los resultados están importados y commiteados
(`d4121df`). Tardó ~22 min en total. Resultados (WRMSSE de validación 2015):

| model | config | objective | WRMSSE |
|---|---|---|---:|
| lightgbm | A | tweedie | 0,653950 |
| lightgbm | B | tweedie | 0,664427 |
| lightgbm | C | tweedie | 0,669796 |
| lightgbm | B | regression | 0,680849 |
| lightgbm | A | regression | 0,688059 |
| SeasonalNaive | – | – | 1,018983 |

**El [GATE] de S3 NO CUMPLE sobre el M5 completo**: con tweedie, la Config. B
(macro completa) es +1,60% peor que la A y la C +2,42% peor. En dev
(`FOODS_3`) cumplía (B 0,267350 y C 0,261044 frente a A 0,284674), así que el
resultado no generaliza del subset al dataset completo. Con objetivo
regression el signo se invierte (B mejora a A en −1,05%), de modo que el
efecto de la macro es pequeño y depende del objetivo.

**Patrón por nivel:** la macro empeora sobre todo los niveles agregados
(L1 +8,2%, L2 +4,8%, L3 +2,8% para B vs. A) y es neutra en los niveles bottom
(L10-L12 entre −0,2% y −0,1%). **SHAP (Config. B):** las 40 columnas macro
suman solo el 3,21% del |SHAP| medio; la primera aparece en el puesto 21
(`fred_TOTALSL_yoy`). Mi hipótesis, aún sin contrastar, es que los `fred_*_z`
de series con tendencia quedan fuera del rango de train en 2015 y los árboles
los usan como proxy del tiempo. Lo trato como *null finding* (riesgo R04), no
como error; detalle en H-15 a H-18 de `docs/DECISIONS.md`.

**Decisiones que le pido** (detalle en §5, puntos 9-11): **D-24** (cómo tratar
el gate NO CUMPLE: no bloquear S4 ni redefinir B a posteriori), **D-25**
(diseño del bootstrap pareado, ya ejecutado: ver arriba) y **D-26** (arranque
de S4 con TFT).

---

## Ajuste de alcance (26-sep-2026)

Desde el informe del 15-sep-2026 se tomaron tres decisiones de alcance,
detalladas en `docs/DECISIONS.md` (D-22, D-23) y ya implementadas en código y
datos. Las resumo aquí para su conformidad; el detalle completo de cada una
está en los §§ correspondientes más abajo.

**(a) US Census Bureau (MARTS) retirado por completo del alcance —
resultado negativo documentado (D-22).** Census se integró en S1, se
corrigió en S2 (bug de `time` como parámetro en vez de predicado, más
alineación a las categorías del M5: 4451 Grocery / 452 General Merchandise /
722 Food Services — la categoría `44000` había resultado idéntica a
`fred_RSXFS`, corr=1,0), y en la selección MI/CCF de S2 las tres series
Census terminaron `excluded_not_significant` (n=48 meses): no aportaban
señal que FRED no tuviera ya. Con ese resultado negativo confirmado, se
retiró Census del alcance en vez de arrastrarlo como código muerto:
`src/data/etl_census.py`, sus tests, `make etl-census`, las constantes
`CENSUS_*` y los datos crudos (`data/raw/census/`,
`census_retail_daily.parquet`) fueron eliminados. La Config. C no cambia
(sigue `fred_TOTALSL`, `fred_UNRATE`; déficit de 2 sobre un top-10
solicitado); sí cambian los conteos de columnas de `feature_store/` y
`features_final/` (ver §4).

**(b) Baselines de S3 acotados a `SeasonalNaive` + LightGBM (D-23).** Se
retiran `Naive`, `AutoETS`, `AutoARIMA` (este trío solo concentraba 12,61 h
de las 18,8 h de presupuesto estadístico medido) y los tres modelos de
demanda intermitente `CrostonClassic`, `TSB`, `ADIDA` — declarado como
limitación explícita: el 78% de las series del M5 es de demanda
intermitente, y se juzga que `SeasonalNaive` + LightGBM con objetivo
tweedie cubren ese caso de forma adecuada para los fines de esta
disertación. `RUN_MATRIX` pasa de 12 a **6 runs** (`SeasonalNaive` +
LightGBM {A,B,C}×tweedie + {A,B}×regression). El presupuesto de cómputo
estadístico + LightGBM baja de ≈19 h a **~1-2 h** (detalle en §6). La
decisión D-18 (usar `statsforecast` en vez de `statsmodels`) sigue vigente,
ahora respaldando un único modelo estadístico en vez de siete.

**(c) S4 (Deep Learning, aún no implementado) acotado a TFT únicamente,
Config. A vs. B (D-23).** Se retiran `DeepAR` y `N-HiTS` del alcance de S4;
la Config. C se mantiene solo para LightGBM, como evidencia adicional para
RQ3. La formulación de H1 no cambia: WRMSSE(TFT_B) < WRMSSE(TFT_A),
bootstrap pareado B=1.000, p<0,05 — ahora comparando exclusivamente
TFT_A vs. TFT_B. Queda pendiente la elección de librería de TFT
(`pytorch-forecasting` o la implementación de `neuralforecast`), ambas ya
declaradas en `environment.yml`.

Estos tres recortes resuelven, en parte, la **opción 3** del §7 de este
informe (recortar alcance en 1-2 sprints para poder correr el fin de S8 una
fracción menor) — no ampliando el cómputo disponible, sino recortando
directamente el alcance de S3 y S4 antes de tocar S5/S6. El §7 conserva sin
resolver la pregunta de fecha de fin de S8.

Como apoyo operativo a la ejecución de S3 en los servidores de la
universidad, se creó además hoy la infraestructura de `docs/SERVIDOR.md`,
`scripts/server/*` y los targets de `Makefile` `server-setup`,
`server-run STAGE=...`, `server-pack` e `import-results TARBALL=...`
(referenciados de nuevo en §6).

## 1. Objetivo y pregunta de investigación

El proyecto diseña, implementa y evalúa un framework end-to-end reproducible (datos → features → modelos → evaluación →
reconciliación, sin capa de serving, D-32) para
predicción jerárquica de demanda minorista, usando el **M5 Walmart Dataset**
(30.490 SKUs × 1.941 días, ~59 millones de observaciones) como benchmark de
referencia en la literatura de forecasting jerárquico.

**Pregunta principal (RQ1):** ¿La incorporación de indicadores macroeconómicos
del FRED (Federal Reserve Economic Data) en la arquitectura Temporal Fusion
Transformer (TFT) reduce de forma estadísticamente significativa el WRMSSE
frente al mismo modelo sin dichas variables? (Alcance acotado a TFT el
26-sep-2026 — ver "Ajuste de alcance"; DeepAR y N-HiTS quedan fuera de S4.)

**Hipótesis (H1):** WRMSSE(TFT_B, con macro) < WRMSSE(TFT_A, sin macro), con
p < 0.05 (bootstrap pareado, B = 1.000). Formulación sin cambios; se acota el
alcance de la comparación a TFT_A vs. TFT_B (antes también DeepAR, N-HiTS).

Preguntas secundarias: ~~viabilidad operativa del framework (API de inferencia
con latencia p95 < 200 ms)~~ (RQ2/H₂ retiradas el 13-oct-2026, D-32) y qué
indicadores FRED aportan mayor poder predictivo incremental (mutual
information / SHAP).

## 2. Alcance

- **Datos:** M5 (Kaggle) + 20 indicadores FRED, unidos en un Feature Store con
  alineación temporal sin look-ahead bias. US Census Bureau (MARTS) se
  integró en S1, se corrigió en S2 y se retiró por completo del alcance el
  26-sep-2026 como resultado negativo documentado (ver "Ajuste de alcance",
  D-22, y §5 punto 5).
- **Modelos comparados:** `SeasonalNaive` y LightGBM (baselines) vs. TFT
  (Deep Learning), cada uno en configuración A (sin macro) y B (con macro);
  la Config. C (top-K macro por mutual information) se evalúa solo para
  LightGBM, como evidencia adicional para RQ3. Acotado el 26-sep-2026 (ver
  "Ajuste de alcance", D-23): quedan fuera de alcance DeepAR, N-HiTS y los
  baselines estadísticos adicionales (`Naive`, `AutoETS`, `AutoARIMA`,
  `CrostonClassic`, `TSB`, `ADIDA`).
- **Reconciliación jerárquica:** Bottom-up, Top-down, MinT-OLS y MinT-WLS
  sobre los 12 niveles del M5.
- **Diseño experimental:** comparación controlada (config. A sin macro vs.
  config. B con macro) manteniendo constante la arquitectura, para aislar el
  efecto causal de las variables exógenas.
- **Entregables finales:** repositorio reproducible en GitHub, ~~API REST
  (FastAPI) para inferencia~~ (retirada, D-32), manuscrito de disertación (formato IMRyD,
  60-80 páginas) y defensa oral.

## 3. Cronograma (9 sprints, 24 semanas — nominal)

| Sprint | Período nominal | Estado | Foco |
|--------|---------|--------|------|
| S0 | jun 2026 | ✅ Completado | Entorno reproducible, descarga M5, catálogo FRED, EDA inicial |
| S1 | jun–jul 2026 | ✅ Completado (cierre real 10-ago-2026) | Pipeline ETL (M5 + FRED + Census — Census retirado el 26-sep-2026, ver "Ajuste de alcance"), Feature Store base |
| S2 | jul–ago 2026 | ✅ **Completado** (cierre real 13-sep-2026) | Feature engineering (lags, rolling stats, banderas, selección macro) |
| S3 | ago 2026 | ✅ **Run completo ejecutado** (3-oct-2026); código completado 15-sep-2026, alcance recortado 26-sep-2026; **cierre formal pendiente** de bootstrap pareado y D-24 | Modelos baseline (`statsforecast`: SeasonalNaive; LightGBM) |
| S4 | ago–sep 2026 | ✅ Técnicamente cerrado (8-oct-2026): gate de validación NO CUMPLE (B +27,5% peor que A, H-22) y **H₁ rechazada en test 2016** (B +24,4% peor que A, IC 95% [+0,156; +0,190], H-23); pendiente de su validación; alcance acotado (26-sep-2026) | TFT (Config. A vs. B) — prueba de H1 |
| S5 | sep 2026 | ✅ Ejecutado (12-oct-2026, H-27/H-28): BU gana en LightGBM A/B y TFT A, MinT-WLS en TFT B; sensibilidad H-25 en test ejecutada el 14-oct (D-31): brecha A/B +6,3%, rechazo de H₁ robusto; pendiente de su validación | Reconciliación jerárquica |
| S6 | sep–oct 2026 | ➖ **Retirado (D-32)**, 13-oct-2026, aceptado por el director | ~~API REST y framework~~ |
| S7 | oct–nov 2026 | ⬜ Pendiente | Escritura de la disertación |
| S8 | nov 2026 | ⬜ Pendiente | Defensa |

El cronograma nominal ubicaba S2 entre jul–ago 2026; el cierre real es
13-sep-2026, un desfase de **~2 sprints** frente al plan original (el mismo
desfase ya visible en S1, que nominalmente cerraba en jul y cerró el 10-ago).
El **§7** de este informe presenta la aritmética completa y las opciones de
re-baseline de S3–S8 para su decisión.

## 4. Avance a la fecha (S0–S2 completados, S3 con su parte de código completada)

### S0–S1 (sin cambios respecto del informe anterior)

Pipeline de datos completo y verificado de extremo a extremo: Feature Store
base, alineación anti look-ahead, reproducibilidad en ~40 s, suite de tests
inicial. Ver el detalle en la versión anterior de este informe o en
[PROJECT_REFERENCE.md](PROJECT_REFERENCE.md).

**Dos correcciones a lo informado en agosto**, encontradas al auditar el
sprint antes de empezar S2:

- **Census Bureau NO era una fuente independiente de FRED.** Un bug en
  `fetch_marts` (envío de `time` como variable en vez de predicado) hacía que
  la API real nunca respondiera, y el pipeline degradaba silenciosamente al
  espejo de FRED (`RSXFS` renombrada) en el 100% de las ejecuciones. Lo
  informado en agosto como "Census Bureau (retail sales)" era, en la
  práctica, la misma serie de FRED bajo otro nombre. **Corregido en S2**
  (ver más abajo).
- **El subset de desarrollo `FOODS_3` no estaba disponible**, pese a que el
  informe de agosto lo reportaba como tal (mitigación del riesgo de cómputo
  R06). La decisión de construirlo estaba documentada pero nunca se había
  ejecutado. **Corregido en S2**: `m5_long_dev/`, `feature_store_dev/` y
  `features_final_dev/` están confirmados en disco.

### S2 (nuevo, completado 13-sep-2026)

- **Census Bureau corregido:** con el bug resuelto y `CENSUS_API_KEY`
  configurada, la fuente efectiva pasó a ser `census_api` (verificado en
  `provenance.json`), con tres categorías alineadas a las categorías del M5
  (`4451` Grocery, `452` General Merchandise, `722` Food Services) en vez de
  la categoría única anterior, que además era numéricamente idéntica a
  `fred_RSXFS` (correlación 1,0000) — colinealidad perfecta sin aportar señal.
  **Actualización 26-sep-2026:** con las tres series Census terminando
  `excluded_not_significant` en la selección MI/CCF de abajo, Census se retiró
  por completo del alcance del proyecto como resultado negativo documentado
  (D-22) — ver "Ajuste de alcance" y §5 punto 5. Los conteos de columnas de
  este mismo bullet ya reflejan ese retiro.
- **Capa gold `features_final/`:** 59.181.090 filas × **123 columnas** (39
  base [19 id/calendario + 20 `fred_*`] + 29 features causales de ventas + 12
  de calendario + 3 banderas de régimen + 40 macro derivada: 20 `_z` + 20
  `_yoy`), particionada igual que `feature_store/` (59.181.090 × 39
  columnas), ~2,0 GB en 60 archivos Parquet. Verificada end-to-end:
  invariante exacto de nulos, recomputación independiente por muestreo, y
  cota de causalidad sobre el Parquet ya escrito. (Cifra vigente al
  26-sep-2026, tras retirar las 3 columnas Census: antes de ese retiro eran
  132 columnas — 42 base y 46 macro derivada — ver "Ajuste de alcance", D-22.)
- **Regla causal endógena:** los lags y estadísticos rolling de `sales` se
  generan con una única función auditada (`causal_expr`), con dos familias
  etiquetadas — H1 (válida solo para un paso) y H28 (segura para pronóstico
  directo a horizonte 28) — porque `y(t-1)` es causal pero **no está
  disponible** al predecir 15 días hacia adelante en un esquema directo.
- **Selección de covariables macro (MI + CCF) sin fuga:** ajustada
  exclusivamente sobre train, con el n efectivo correcto (48 meses, no las
  59,2 M filas — las macro son nacionales y mensuales), estabilizada por
  bootstrap de bloques móviles y filtrada por test de permutación.
- **Escalador z-score:** ajustado sobre el frame macro diario de train
  (1.433 días), persistido y auditable.
- **Catálogo de features:** `docs/feature_catalog.md`, generado
  automáticamente desde el registro de features, con % de nulos medido sobre
  el artefacto real y justificación teórica citada.
- **Calidad de código:** suite ampliada a **336 tests, 83,33% de cobertura**
  real (sin módulos excluidos).

### S3 (nuevo, parte de código completada 15-sep-2026 — run completo pendiente)

- **Métrica WRMSSE/RMSSE implementada desde cero** (`src/evaluation/metrics.py`),
  literalmente, sin atajos: es el instrumento con el que se leerán todas las
  comparaciones de modelos de S3 a S6. Al implementarla aparecieron dos
  defectos que habrían contaminado silenciosamente cualquier cifra del
  Cap. 4 — ver el detalle en el §5 de este informe (H-11, H-12).
- **Jerarquía oficial de 12 niveles verificada** (`src/evaluation/hierarchy.py`):
  42.840 series en total (1, 3, 10, 3, 7, 9, 21, 30, 70, 3.049, 9.147, 30.490),
  con coherencia exacta entre el total nacional y la suma de las 30.490
  series hoja.
- **Protocolo de backtesting** (`src/models/splits.py`): 13 orígenes de
  pronóstico rodantes en 2015 (validación) y 5 en la ventana de test
  efectiva de 2016 (H-01, ver más abajo), cada uno con horizonte h=28.
- **Dataset de modelado A/B/C** (`src/models/dataset.py`): ensambla, sobre
  `features_final/` (ya cerrada en S2), las tres configuraciones del §4.4
  del plan — Config. A (36 columnas, sin macro), B (76, vector completo tras
  retirar las columnas Census el 26-sep-2026 — era 82; ver "Ajuste de
  alcance", D-22) y
  C (40, top-2 por MI seleccionado en S2). Al construirlo por primera vez
  aparecieron dos defectos de diseño importantes, ambos corregidos y
  descritos en el §5: la disponibilidad de la macro a horizonte de
  pronóstico (H-09) y un error de nombrado que dejaba a la Config. B sin
  sus columnas de Census (H-10).
- **Baselines estadísticos acotados a `SeasonalNaive` (26-sep-2026, D-23):**
  se retiraron `Naive`, `AutoETS`, `AutoARIMA` (este trío concentraba 12,61 h
  de las 18,8 h de presupuesto estadístico medido) y los tres modelos de
  demanda intermitente `CrostonClassic`, `TSB`, `ADIDA` — declarado como
  limitación explícita: el 78,2% de las series del M5 tiene más de la mitad
  de sus días en cero, y se juzga que `SeasonalNaive` + LightGBM (objetivo
  tweedie) cubren ese caso de forma adecuada. `SeasonalNaive` se entrena vía
  `statsforecast` sobre las 30.490 series hoja; el cambio de motor respecto
  del plan (statsmodels → statsforecast, D-18) sigue vigente, ahora
  respaldando un único modelo estadístico en vez de siete.
- **Baseline LightGBM directo a h=28**, con hiperparámetros fijos e
  idénticos entre A/B/C (para que el [GATE] sea interpretable causalmente),
  e importancia SHAP para RQ3.
- **Orquestador único de los 6 runs del sprint** (`src/models/run_baselines.py`
  — `RUN_MATRIX` recortado de 12 a 6 el 26-sep-2026: `SeasonalNaive` +
  LightGBM {A,B,C}×tweedie + {A,B}×regression), que evalúa el [GATE] de S3
  (¿mejora la Config. B sobre la A?) y trata un resultado negativo como un
  null finding publicable (riesgo R04), nunca como un error.
- **Ensayo en el subset dev (`FOODS_3`), re-ejecutado el 26-sep-2026 ya con
  el alcance recortado** (sin Census, solo `SeasonalNaive` + LightGBM): el
  [GATE] **CUMPLE** — ver la tabla actualizada y su comparación con la
  cifra previa (con Census) en §6. **Estas cifras son de un solo subset de
  desarrollo y no son comparables con la literatura del M5**; los
  resultados definitivos requieren el run sobre el M5 completo (§6).
- **Calidad de código:** suite ampliada a **531 tests aprobados, 81,58% de
  cobertura** real (cifra vigente al 26-sep-2026, tras eliminar
  `etl_census.py` y sus tests — ver "Ajuste de alcance").

## 5. Decisiones que requieren su validación

### De S1 (sin resolver — más urgentes ahora que el diseño experimental se congela en S3)

1. **Cobertura real del test set — RESUELTO en S3.** Los archivos públicos de
   Kaggle del M5 terminan en el día 1.941 (2016-05-22), 28 días antes del fin
   nominal del calendario (2016-06-19) — esos 28 días son el conjunto oculto
   de la competencia y no están disponibles públicamente. Entre las dos
   alternativas que le presenté en el informe anterior (declarar el test
   como 2016-01-01 → 2016-05-22, 143 días, costo cero; o recuperar el ground
   truth de `M5-methods` para comparar directamente con Makridakis et al.,
   2022), **adopté la primera para poder cerrar el diseño experimental de
   S3**: `src/config.py` fija `M5_TEST_END_EFFECTIVE = "2016-05-22"` y
   `M5_TEST_N_DAYS = 143` (5 ventanas completas de horizonte 28);
   `M5_TEST_END` (especificación oficial) no se toca. Se renuncia con esto a
   la comparabilidad numérica directa con la tabla de Makridakis et al.
   (2022), declarado como limitación en el Cap. 3. Se lo comunico para su
   conformidad — el test set queda congelado a partir de aquí.
2. **Rezago de alineación de las variables macro.** Las series FRED se
   alinean con un rezago de 1 mes calendario (el dato de enero está
   disponible desde el 1 de febrero), tal como especifica el plan original.
   En la práctica, varias series se publican a mitad del mes siguiente (p.ej.
   el CPI hacia el 13 de febrero), por lo que el criterio es ligeramente
   optimista (~2 semanas). **Decisión tomada para S2: se mantiene en 1 mes**,
   y la limitación queda declarada en el Cap. 3. Lo comunico para su
   conformidad, no como pregunta abierta.

### Nuevas, surgidas al implementar S2

3. **Ventana canónica de entrenamiento `d ≥ 366`.** `sales_lag_365` deja
   nulos los primeros 365 días de cada serie (~25,5% del train). En vez de
   dejar que cada modelo de la comparativa use todas las filas que tolera
   (LightGBM acepta nulos, el TFT no), se fija un origen de entrenamiento
   único (`d_366`, 2012-01-29) para **todos** los modelos, de modo que la
   tabla comparativa del Cap. 4 no confunda el efecto del modelo con el
   efecto del tamaño del training set. Propongo mantenerla; es reversible
   (es una constante de configuración).
4. **Bandera `is_active`.** El 20,78% de `sell_price` nulo no es un dato
   faltante: son filas anteriores a que el ítem se introdujera en esa
   tienda. Se añade la bandera `is_active` (activa desde la primera venta
   observada de la serie) para que S3/S4 filtren esas filas en vez de
   imputar un precio inexistente. Se usa solo para excluir filas de
   entrenamiento, nunca como input del modelo — no sesga el pronóstico, pero
   requiere declarar el criterio en el Cap. 3.
5. **Categorías Census — RETIRADO del alcance el 26-sep-2026 (D-22).** Al
   corregir el bug de la API (punto anterior en §4), la categoría única
   usada hasta entonces (`44000`, total de retail) se había reemplazado por
   tres categorías alineadas a las categorías del M5 (`4451` Grocery, `452`
   General Merchandise, `722` Food Services), porque `44000` resultó ser
   idéntica a una serie FRED ya en el vector macro (correlación 1,0). En la
   selección MI/CCF de S2 (punto 6, abajo), las tres series Census
   terminaron `excluded_not_significant` (n=48 meses) — sin aportar señal
   única sobre FRED. Con ese resultado negativo confirmado, decidí retirar
   Census por completo del alcance del proyecto: código
   (`src/data/etl_census.py`, sus tests, `make etl-census`, constantes
   `CENSUS_*`) y datos crudos eliminados (ver D-22 en `docs/DECISIONS.md`, y
   "Ajuste de alcance" al inicio de este informe). Se documenta como
   resultado negativo, no como eliminación silenciosa; ya no requiere su
   conformidad como cambio de especificación pendiente.
6. **Config. C (top-K por mutual information) obtiene 2 covariables, no 10.**
   Con el n efectivo real (48 meses), de los 23 indicadores candidatos solo 2
   (`fred_TOTALSL`, `fred_UNRATE`) superan el criterio conjunto de
   significancia estadística y elegibilidad — 7 tienen información mutua
   prácticamente nula y 14 más no superan un test de permutación al 5%. No es
   un fallo del pipeline: el artefacto que lo calcula lo documenta
   explícitamente. Es una limitación real de la Config. C tal como está
   especificada en el §4.4 del plan, y afecta directamente cuántas
   covariables macro entrarán al tratamiento correspondiente del TFT.
   Necesito su criterio: mantener el top-2 real, relajar el umbral de
   significancia, o replantear el criterio de selección de la Config. C.

### Nuevas, surgidas al implementar S3

7. **[HALLAZGO MÁS IMPORTANTE DEL SPRINT] Las covariables macro no estaban
   disponibles en el origen de un pronóstico a horizonte 28, pese a que la
   regla anti look-ahead de S1/S2 (D-02) ya se había revisado.** El rezago
   de alineación de 1 mes (`FRED_ALIGN_LAG_MONTHS`) garantiza que el dato
   macro de la fecha `t` sea *causal* respecto de `t` — pero un pronóstico
   DIRECTO a h=28 se emite desde un origen `T`, no desde `t`: verificado
   sobre el artefacto real, desde un origen `T = 2015-01-15` el horizonte
   llega hasta 2015-02-12, y los días de febrero reciben la macro de
   enero-2015, que bajo la propia regla del proyecto solo se publica el
   2015-02-01 — **después** del origen. Aproximadamente la mitad de los días
   del horizonte estaban afectados. Es el mismo error conceptual que ya
   corregimos en S2 para los lags de ventas (D-12), sin corregir entonces
   para la capa macro, y afecta directamente al brazo de tratamiento de H₁
   (Config. B/C) y al riesgo R07.

   **Corregido** con un rezago adicional de modelado
   (`MACRO_MODEL_LAG_MONTHS = 2`, D-15), aplicado únicamente al ensamblar el
   dataset de cada modelo (`src/models/dataset.py`) — **no** requirió
   reconstruir `features_final/`. Consideré y descarté la alternativa de
   congelar la macro en el valor del origen (más informativa, pero exige
   duplicar ×28 las filas de entrenamiento o añadir `h` como feature); el
   rezago de 2 meses es demostrablemente seguro y mantiene la tabla única.
   Costo aceptado: se pierde ~1 mes de información en los días tempranos
   del horizonte.

   Esta corrección introdujo, además, un segundo efecto colateral menor: un
   segundo "warm-up" de entrenamiento (la covariable `_yoy` necesita 12
   meses de historia, que con el rezago de 2 meses solo está disponible
   desde 2012-02-01). Fijé `MODEL_TRAIN_START_EFFECTIVE = "2012-02-01"`
   (D-16) como origen real de entrenamiento para las tres configuraciones
   —incluida A, que no usa macro— por el mismo motivo que ya fijamos
   `MODEL_TRAIN_START` en S2 (D-14): que las tres compartan una única
   ventana de entrenamiento. Costo medido: 3 días de 1.068 (0,28% del
   train).

   **Por qué requiere su validación:** es un cambio de especificación
   respecto del §4.3 del plan maestro (endurece el criterio de
   disponibilidad macro más allá de lo que el plan preveía) y debe quedar
   declarado en el Cap. 3 junto con la limitación de D-03. Es, además, el
   hallazgo con mayor impacto potencial sobre la validez de H₁ de todo el
   sprint: sin esta corrección, cualquier ventaja medida de la Config. B
   sobre la A podría deberse en parte a una fuga de información hacia el
   futuro, no a la señal genuina de las covariables macro.

8. **Sustitución de motor para los baselines estadísticos: statsforecast en
   vez de statsmodels.** El plan (§S3) especifica statsmodels "sobre
   subconjunto representativo", pero el entregable exige WRMSSE en los 12
   niveles para todos los baselines, lo que requiere pronósticos
   bottom-level para las 30.490 series — `statsforecast` (ya pinneado en el
   entorno) lo hace viable en paralelo sobre 16 cores. Añadí además tres
   modelos de demanda intermitente (`CrostonClassic`, `TSB`, `ADIDA`,
   benchmarks oficiales del M5) porque el 78,2% de las series tiene más de
   la mitad de sus días en cero. Solicito su conformidad con este cambio de
   motor.

   **Actualización 26-sep-2026 (D-23):** el alcance de baselines
   estadísticos se acotó a un único modelo, `SeasonalNaive` — se retiraron
   `Naive`, `AutoETS`, `AutoARIMA` y los tres modelos de demanda
   intermitente (`CrostonClassic`, `TSB`, `ADIDA`), declarado como
   limitación explícita (ver "Ajuste de alcance"). La decisión de este
   punto (`statsforecast` en vez de `statsmodels`) sigue vigente, ahora
   respaldando ese único modelo en vez de siete.

### Nuevas, surgidas del run completo de S3 (3-oct-2026)

9. **[Requiere su criterio — D-24] El [GATE] de S3 NO CUMPLE sobre el M5
   completo (H-16).** B +1,60% y C +2,42% peor que A con tweedie; el signo se
   invierte con regression (B −1,05%). Propongo: (i) no bloquear S4, porque
   es un *null finding* previsto en R04 y no un error; (ii) **no redefinir la
   Config. B a posteriori** mirando validación; (iii) si se quiere probar
   variantes de covariables para el TFT (solo `_yoy`, o sin los `_z` de
   series con tendencia), declararlas **antes** de ver resultados del TFT,
   justificadas por H-16, como análisis secundario, y mantener la Config. B
   original como brazo principal de H₁. Descarté bloquear S4 hasta "arreglar"
   B (p-hacking) y cambiar B en silencio. Necesito su conformidad.
10. **[Ejecutado el 3-oct-2026; requiere su conformidad — D-25] Bootstrap
    pareado.** Resultado en "Novedades (4-oct-2026)": ninguna mejora macro
    significativa (A vs B tweedie p=0,950; C significativamente peor;
    A vs B regression p=0,102). Le pido su conformidad con la **limitación
    declarada**: los niveles agregados (L1: una serie; L2/L4: tres) aportan una
    contribución casi constante entre réplicas, y el bootstrap por ventanas
    temporales queda fuera de alcance; la sensibilidad con re-agregación de la
    jerarquía queda como análisis opcional. Diseño aplicado:
    Remuestreo con reemplazo de series dentro de cada uno de los 12 niveles
    (estratificado) sobre las contribuciones `w_i·RMSSE_i`, mismos índices
    para ambos modelos, B=1.000, semilla fija, IC 95% percentil de la
    diferencia de WRMSSE, p unilateral (B<A) y d de Cohen sobre diferencias
    por serie (plan §5.3), en un módulo nuevo `src/evaluation/bootstrap.py`.
    Lo aplicaría primero a LightGBM A vs. B en validación (cierra el gate de
    S3 con significancia) y luego a TFT_A vs. TFT_B en test. La alternativa,
    remuestrear solo el nivel 12 y re-agregar la jerarquía, es más fiel pero
    mucho más costosa; la dejaría como análisis de sensibilidad.
11. **[Requiere su criterio — D-26] Arranque de S4 (TFT).** Propongo
    `neuralforecast` (covariables futuras/históricas/estáticas nativas,
    ecosistema Nixtla compartido con `statsforecast` y
    `hierarchicalforecast` de S5; `pytorch-forecasting` es más pesado en
    memoria con 30.490 series largas). HPO con Optuna sobre `FOODS_3`
    tuneando **solo la Config. A** y congelando esos valores para B
    (conservador frente a H₁); ≥3 semillas por configuración; macro como
    covariable futura con el rezago de 2 meses (D-15); evaluación única en
    test 2016. La **GPU es obligatoria** para el run completo y ya está
    confirmada: NVIDIA H200 (141 GB). Adicionalmente le propongo que el
    pronóstico principal de cada configuración sea la **media de las 3
    semillas**, reportando además la dispersión por semilla (la variabilidad
    entre ejecuciones de LightGBM fue ~0,0013, H-19).
12. **[Informativo — H-15] El early stopping de LightGBM usa las mismas
    ventanas de validación sobre las que se reporta el WRMSSE.** El WRMSSE de
    validación es por tanto algo optimista, igual para A/B/C (no sesga el
    gate a favor de ninguna) y aceptable porque la validación cumple el rol
    de HPO y H₁ se prueba en test 2016 (D-21). Para S4 separaré el holdout de
    early stopping del de reporte.

## 6. Próximos pasos: cerrar S3 y arrancar S4

Sobre `features_final/` ya construida y verificada, S3 entrena los modelos
baseline (statsforecast + LightGBM) en configuración con y sin covariables
macro, estableciendo el punto de comparación de H1 antes de los modelos de
Deep Learning en S4. La parte de código del sprint quedó completa el
15-sep-2026 (alcance recortado el 26-sep-2026, ver "Ajuste de alcance") y el
run completo se ejecutó el 3-oct-2026 y el bootstrap pareado el mismo día;
quedan pendientes dos cosas antes de considerar S3 formalmente cerrado (ver el
último apartado de esta sección).

### Resultado del [GATE] de S3 — sobre el M5 completo: NO CUMPLE (3-oct-2026)

El [GATE] del sprint (¿WRMSSE(Config. B, macro completa) < WRMSSE(Config. A,
sin macro), bajo el mismo objetivo e hiperparámetros?) se evaluó sobre el M5
completo (30.490 series, validación 2015, 13 orígenes) — tabla en
"Novedades", arriba. **NO CUMPLE**: con tweedie, B 0,664427 vs. A 0,653950
(+1,60% peor) y C 0,669796 (+2,42% peor); con regression, B 0,680849 mejora a
A 0,688059 (−1,05%). Delta por nivel (tweedie, B vs. A): L1 +8,2%, L2 +4,8%,
L3 +2,8%, L4 +1,7%, L5 +2,9%, L6 +1,5%, L7 +2,1%, L8 +0,4%, L9 +0,9%,
L10 −0,2%, L11 −0,1%, L12 −0,1%; la macro daña sobre todo los niveles
agregados. SHAP de la Config. B: las 40 columnas macro suman el 3,21% del
|SHAP| medio total. Es un resultado nulo, previsto por R04 y publicable; la
significancia estadística queda pendiente del bootstrap (D-25). Un matiz
metodológico (H-15): el early stopping usa las mismas ventanas que el WRMSSE
reportado, por lo que las cifras de validación son algo optimistas, igual
para A/B/C.

**Contraste con dev.** El mismo gate, evaluado el 26-sep-2026 sobre el subset
de desarrollo `FOODS_3` (13 orígenes, `results/baseline_results_dev.csv`),
**cumplía**; lo conservo como contraste, no como resultado:

| model | config | objective | WRMSSE | train (s) |
|---|---|---|---:|---:|
| lightgbm | C | tweedie | 0,261044 | 50 |
| lightgbm | B | tweedie | 0,267350 | 82 |
| lightgbm | A | tweedie | 0,284674 | 66 |
| lightgbm | B | regression | 0,291706 | 65 |
| lightgbm | A | regression | 0,319412 | 54 |
| SeasonalNaive | – | – | 0,434898 | 160 |

**[GATE] CUMPLE en dev**: WRMSSE(B)=0,267350 < WRMSSE(A)=0,284674 (−6,1%);
Config. C (0,261044) mejora −8,3% sobre A — un resultado que sigue
apuntando, igual que en el informe anterior, a que las 2 covariables
curadas concentran más señal que el vector completo. La cifra de B
reportada el 15-sep-2026 (con Census, Config. B en 82 columnas) era
0,266499; la diferencia con la B actual sin Census (76 columnas, 0,267350)
es de apenas ~0,0009 —
sin relevancia práctica, y coherente con que las tres series Census
resultaron `excluded_not_significant` en la selección MI/CCF (§5, punto 5):
confirma que Census no aportaba señal. Lo destaco con la debida cautela
habitual: era un solo subset de desarrollo y **el resultado no generalizó al
dataset completo** (arriba), lo que ilustra por qué el subset sirve para
iterar y no para concluir. Tampoco es comparable con la literatura del M5.

### Presupuesto de cómputo medido (run completo, 3-oct-2026)

El run en el servidor universitario (`run_pipeline.sh all`, host
`4a57c1060526`) midió cifras muy inferiores a las estimadas (H-17):

- **Duración total ~22 min:** `data` 16 s (datos ya presentes), `features`
  78 s, `baselines` 1.210 s (~20 min).
- `SeasonalNaive`: **138,9 s** en total (~5 s por origen), frente a ≈0,65 h
  estimadas. LightGBM: **98-183 s** de entrenamiento por run.
- **Memoria:** pico máximo medido de **30,5 GB** (B/regression, 25.858.908
  filas de train); A/tweedie 16,3 GB, B/tweedie 24,2 GB, C/tweedie 19,3 GB,
  A/regression 21,1 GB, reentrenamiento de B para SHAP 22,6 GB. La
  extrapolación previa (~50-52 GB) era pesimista (~1,7×); el
  requisito se corrige de ≥64 GB a **≥40 GB recomendados** para S3.
- La palanca de recortar orígenes de validación de 13 a 4 ya no hace falta.
- **S4 no hereda estas cifras:** el TFT corre en GPU y su memoria y tiempo se
  medirán aparte.

La infraestructura de `docs/SERVIDOR.md`, `scripts/server/*` y los targets de
`Makefile` (`server-setup`, `server-run STAGE=...`, `server-pack`,
`import-results TARBALL=...`) quedó validada en este run.

### Qué falta para cerrar S3 formalmente

El run completo y el bootstrap pareado **ya no son pendientes**, ni lo son
H-18 y H-19. Falta:

1. **Su conformidad con D-24** (tratamiento del gate NO CUMPLE sin bloquear
   S4 ni redefinir B a posteriori), junto con la limitación del bootstrap
   (D-25) y D-26 (§5, puntos 9-11).
2. **Revisión cruzada de la regla anti look-ahead conmigo** (R07), que incluye
   explícitamente H-09 (§5, punto 7) además de su alcance original endógeno
   y macro (D-02, D-12), antes de que el diseño experimental quede congelado
   para S4.

### Plan de S4 (propuesta, pendiente de su validación)

Coherente con D-26. Fases:

- **Fase 0 — Decisiones.** Su conformidad con D-24 y D-26 (`neuralforecast`
  para el TFT; HPO solo en Config. A y congelado para B; ≥3 semillas; ajuste
  final en train+val y evaluación única en test 2016). Propuesta adicional:
  el pronóstico principal de cada configuración es la media de las 3
  semillas, con la dispersión por semilla como información complementaria.
- **Fase 1 — Dataset TFT** (`src/models/tft_data.py`). Formato Nixtla
  (`unique_id`, `ds`, `y`), reutilizando el dataset de modelado, el rezago
  macro de 2 meses y `MODEL_TRAIN_START_EFFECTIVE`. El TFT aprende de la
  historia cruda de `y`, no de los lags/rolling de LightGBM. Config. A:
  calendario + precio + SNAP/eventos como covariables futuras y la jerarquía
  como estáticas; Config. B: A + las 40 columnas macro (`_z`/`_yoy`) como
  covariables futuras, disponibles en todo el horizonte gracias al rezago.
- **Fase 2 — Entrenamiento y predicción** (`src/models/tft.py`). Mismas 13
  ventanas de validación 2015 y el mismo esquema de pronóstico que LightGBM,
  para reutilizar sin cambios el evaluador WRMSSE y el bootstrap. Early
  stopping con holdout separado de las ventanas de reporte (H-15).
- **Fase 3 — Benchmark de coste.** Depuración en `FOODS_3` en CPU local con
  pocas épocas; luego medir tiempo por época y memoria en la H200 antes de
  comprometer runs largos.
- **Fase 4 — HPO con Optuna** (`src/models/tune_tft.py`) en la H200 sobre
  `FOODS_3`, solo Config. A. **Hecha (5-oct-2026, H-21):** 35 trials (21
  completos, 14 podados), ganador `hidden_size=128`, `learning_rate=5,59e-4`,
  `dropout=0,042`, `input_size=168` (`val_loss=13,2123`); solo `input_size`
  importa (fANOVA 0,70). El ganador queda en el máximo de dos rejillas pero
  no se amplía el espacio (memoria de la Config. B y ganancia por debajo del
  ruido); se declarará como limitación. Peor caso por run de B ≈81 min.
- **Fase 5 — Runs finales en el servidor (implementada 5-oct-2026, pendiente
  de ejecución).** TFT A y B × 3 semillas sobre el
  M5 completo; [GATE CRÍTICO] en validación; luego evaluación conjunta única
  en test 2016: TFT_A, TFT_B, LightGBM A/B (reentrenados hasta 2015-12-31) y
  SeasonalNaive; H₁ se contrasta con el bootstrap pareado TFT_A vs TFT_B en
  test.

Infraestructura: etapas `tft` y `tft-test` en `run_pipeline.sh` y targets
`tft-dev`, `tft-tune`, `tft`, `tft-test`, `tft-check`; `run_dl.py` como orquestador
(`results/dl_results.csv`).

**Fase 5, plan detallado (implementada 5-oct-2026, aprobada por el usuario;
pendiente de ejecución y de su validación del gate):** etapa de validación (6
runs: B y A × 3 semillas, 1 proceso por GPU, 3 en paralelo por la RAM de 128
GB del contenedor, luego ensambles) con el [GATE CRÍTICO] WRMSSE_val(TFT_B) < WRMSSE_val(TFT_A);
el gate no dispara solo la etapa de test, que se lanza aparte (`make
tft-test`, con 2 procesos en paralelo, guardia `--allow-test` y centinela) tras revisarlo. Si NO CUMPLE, se trata como
en D-24 (null finding) y se sigue a test sin cambiar covariables, a su
validación. Coste estimado: val ≤3 h de pared y test ≤4,2 h. Detalle en D-28,
`docs/PROJECT_REFERENCE.md` §16 y H-21.

**Decisiones que le pido para S4:** (a) D-26 (librería, HPO solo en A,
protocolo de evaluación) y (b) usar la media de las 3 semillas como pronóstico
principal de cada configuración.

## 7. Re-baseline del cronograma S3–S8

**Nota (3-oct-2026):** hoy es 3 de octubre y el fin nominal de S8 es el
24-nov-2026, es decir, quedan **~7,5 semanas**. S3 cerró su run ~6,5 semanas
después de su fin nominal (18-ago-2026) y su cierre formal sigue pendiente
(§6). La decisión de re-baseline sigue sin tomarse y es **más urgente**: con
S4–S8 aún por delante, el desfase acumulado ya consume casi todo el margen
nominal. No fijo fechas nuevas; quedan las opciones de más abajo para su
decisión.

**Nota (26-sep-2026):** la sección "Ajuste de alcance", al inicio de este
informe, ya resuelve parcialmente la opción 3 de abajo — el recorte de
alcance en S3 (baselines) y S4 (Deep Learning) se ejecutó directamente, sin
esperar a esta decisión. Lo que sigue sin resolverse es la fecha de fin de
S8 y si corresponde además recortar alcance en S5/S6 (**actualización 13-oct:** S6 se retiró, D-32).

El cronograma original asigna a S3–S8 una duración conjunta de **17 semanas**
(S3: 3, S4: 3, S5: 3, S6: 2, S7: 3, S8: 3), con fin nominal de S8 el
24-nov-2026. Desde el 15-sep-2026 (fecha del informe anterior) hasta esa
fecha nominal quedaban **~10 semanas** — es decir, el cronograma original
para S3–S8 ya no cabía en el tiempo nominal restante (17 semanas de trabajo
contra 10 semanas de calendario disponible). El recorte de alcance del
26-sep-2026 (ver "Ajuste de alcance") reduce parte de esa brecha, pero no
la cierra por sí solo; la aritmética completa de semanas no se recalcula en
este informe y queda para el próximo corte, una vez cerrado formalmente S3.

Esta sección sigue **sin resolverse** desde el informe anterior y es ahora
**más urgente**: S3 cierra su parte de código el 15-sep-2026 (el mismo
desfase de ~2 sprints ya visible en S1/S2), y el sprint todavía no está
formalmente cerrado — falta ejecutar el run sobre el M5 completo en los
servidores de la universidad (§6) antes de poder empezar S4 con la
comparativa baseline definitiva. Cada sprint que repite el patrón de S1/S2
(cierre real ~1 mes después del nominal) reduce el margen disponible para
absorber el desfase sin tocar S4–S8.

No corresponde a este informe fijar una fecha nueva unilateralmente; lo que
seguimos son las opciones concretas para que usted decida:

1. **Comprimir S3–S8 a las ~10 semanas restantes**, manteniendo el fin nominal
   (24-nov-2026). Requiere paralelizar sprints que hoy son secuenciales (p.
   ej. empezar la escritura de metodología de S7 en paralelo con S4/S5) o
   recortar alcance (menos modelos de reconciliación, ~~API mínima en vez de
   framework completo en S6~~ — S6 retirado, D-32).
2. **Correr el fin de S8 ~7 semanas** (lo ya perdido en S1–S2), a
   ~12-ene-2027, manteniendo las 17 semanas de duración de S3–S8 sin recortar
   alcance ni paralelizar.
3. **Combinación:** recortar alcance en 1-2 sprints (los candidatos naturales
   son ~~S6, API REST — podría reducirse a un servicio mínimo~~ (retirado, D-32) y S5,
   limitando la reconciliación jerárquica a MinT-OLS/WLS sin Bottom-up/
   Top-down como comparación completa) y correr el fin de S8 una fracción
   menor, p. ej. 3-4 semanas en vez de 7.

Mi recomendación es la opción 3, pero la decisión final —qué recortar y
cuánto correr la fecha— es suya.

---


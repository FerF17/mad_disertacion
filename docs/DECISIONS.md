# Registro de Decisiones y Hallazgos

Decisiones de diseño y hallazgos que **no se deducen leyendo el código**: el
porqué detrás de cada elección, y los problemas descubiertos al implementar
que afectan al diseño experimental de la disertación.

Cada entrada indica el sprint en que se tomó, para poder reconstruir el
razonamiento cuando llegue la redacción del Capítulo 3 (Metodología).

---

## H-01 · El test set pierde 28 días: los datos públicos terminan antes

**Sprint S1 · Estado: cerrado en S3 (15-sep-2026) · Impacto: ALTO**

**Aclaración (S2):** una auditoría previa a S2 encontró que PROJECT_REFERENCE §13
listaba este hallazgo como pre-requisito a resolver *antes de empezar* S2. No lo es:
todo lo que S2 calcula y que podría filtrar información (z-scores del escalador
macro, selección MI/CCF) se computa exclusivamente sobre train 2011–2014, un rango
que no toca en absoluto el test set ni su definición. **H-01 bloquea S3** (donde el
test set queda congelado para la comparación TFT_A vs. TFT_B), **no bloqueaba S2**.
La tabla de pendientes de PROJECT_REFERENCE §2 se corrigió en consecuencia.

`calendar.csv` cubre 1.969 días (hasta **2016-06-19**), pero
`sales_train_evaluation.csv` solo contiene `d_1 … d_1941` (hasta
**2016-05-22**). Los últimos 28 días (`d_1942 … d_1969`) son el conjunto de
evaluación oculto de la M5 Competition y **no están en los archivos públicos
de Kaggle**.

`src/config.py` declaraba `M5_TEST_END = "2016-06-19"`. De haberse mantenido
sin más, el test set habría tenido 28 días sin ground truth y el WRMSSE se
habría calculado sobre datos inexistentes.

**Qué se hizo:** no se modificó `M5_TEST_END` — es la especificación oficial y
hay tests que la fijan. Se añadieron constantes que expresan la cobertura real
(`M5_SALES_END = "2016-05-22"`, `M5_SALES_LAST_D = 1941`) y un test que falla
si el test set configurado deja de solaparse con datos observados. El pipeline
opera sobre la cobertura real.

**Consecuencia medida:** el test set efectivo tiene **143 días** (2016-01-01 →
2016-05-22), el 7,4% de las filas, en vez de los 171 nominales.

**Decisión pendiente (S1/S2) — dos opciones consideradas:**

1. Declarar el test como 2016-01-01 → 2016-05-22 en la metodología. Son 5
   ventanas completas de h = 28, suficiente para la evaluación. Coste: cero.
2. Recuperar los 28 días finales del repositorio oficial `M5-methods` en
   GitHub, que publicó el ground truth tras la competición. Permite reportar
   el horizonte oficial completo y comparar con la tabla de resultados del
   paper de Makridakis et al. (2022).

**Decisión tomada (S3, 15-sep-2026):** se elige la opción 1. `src/config.py`
añade `M5_TEST_END_EFFECTIVE = M5_SALES_END` ("2016-05-22") y
`M5_TEST_N_DAYS = 143`; `src/models/splits.py::test_windows` genera las
`BACKTEST_N_ORIGINS_TEST = 5` ventanas de test sobre
`M5_TEST_START..M5_TEST_END_EFFECTIVE`, nunca sobre `M5_TEST_END`.
`M5_TEST_END` **no se modifica**: sigue siendo la especificación oficial del
M5 y hay un test que la fija (`TestM5Constants.test_temporal_split_order`);
lo que cambia es que ningún módulo de modelado la usa ya para acotar datos
observados.

**Consecuencia aceptada:** se renuncia a la comparabilidad numérica directa
con la tabla de resultados de Makridakis et al. (2022) — la opción 2 queda
descartada, no solo pospuesta, porque el coste de recuperar y validar el
ground truth de `M5-methods` no se justificaba frente al coste cero de la
opción 1 para el diseño experimental de esta disertación (A vs. B vs. C, no
una comparación directa contra la tabla de la competencia). Se declara como
limitación explícita en el Cap. 3.

---

## H-02 · La API del Census Bureau exige clave desde 2026

**Sprint S1 · Estado: cerrado en S2 · Impacto: MEDIO**

La API MARTS del Census era de acceso libre para volúmenes bajos. Desde 2026
exige clave: sin ella responde **HTTP 200 con una página HTML "Missing Key"**,
no un código de error. El fallo llegaba al pipeline como
`Expecting value: line 1 column 1`, que no dice nada sobre la causa.

**Qué se hizo:** `etl_census.py` detecta el cuerpo no-JSON y lo convierte en un
mensaje accionable. Si la API no responde, degrada al espejo de FRED (`RSXFS`,
que es el mismo dato redistribuido) y registra la fuente efectivamente usada en
`data/raw/census/provenance.json`. El pipeline nunca queda bloqueado y el
origen del dato nunca es ambiguo al redactar los resultados.

**Pendiente (cerrado en S2):** se solicitó la clave gratuita en
<https://api.census.gov/data/key_signup.html> y se definió `CENSUS_API_KEY` en
`.env`. Con clave, la API responde y `data/raw/census/provenance.json` registra
`"source": "census_api"` sobre las tres categorías reales de MARTS — ya no hay
degradación al espejo de FRED en el camino normal. Lo que impedía que la clave
por sí sola resolviera el problema era un bug independiente en `fetch_marts`,
documentado y corregido como **H-05**: sin ese arreglo, la API con clave válida
seguía respondiendo HTTP 400 y el pipeline caía igual al fallback. El objetivo
declarado en el plan — fuente Census independiente y auditable, no un espejo de
FRED — se cumple ahora en el camino principal.

**Actualización 2026-09-26:** el US Census Bureau (MARTS) fue retirado por
completo del alcance del proyecto — resultado negativo documentado: en la
selección MI/CCF de S2 las tres series Census quedaron `excluded_not_significant`
(H-08), sin aportar señal única sobre FRED. `etl_census.py`, sus tests,
`CENSUS_API_KEY`/`CENSUS_*`, `make etl-census` y `data/raw/census/` fueron
eliminados. Ver D-22.

---

## H-03 · Caché ciego: el catálogo extendido se truncaba en silencio

**Sprint S1 · Estado: corregido · Impacto: ALTO si no se hubiera detectado**

`download_all_series` y `build_fred_daily` devolvían el artefacto cacheado sin
comprobar **qué series contenía**. Pedir el catálogo extendido (20 indicadores)
sobre un caché con solo los 8 core devolvía 8 columnas sin ninguna advertencia.

La **configuración B** del diseño experimental (§4.4 del plan) es precisamente
"todos los features de A más el vector macro completo". De no haberse
detectado, el experimento principal de H₁ se habría entrenado con un vector
macro truncado al 40%, y el resultado — confirmatorio o nulo — no habría
respondido a la pregunta formulada.

**Qué se hizo:** ambas funciones comparan ahora el catálogo solicitado contra
las columnas del caché y reconstruyen si falta alguna. Hay tests dedicados.

**Lección transferible:** un caché que ignora los parámetros de la petición no
es idempotencia, es corrupción silenciosa. Aplica igual a los checkpoints de
modelos en S4.

---

## H-04 · `verify_fred_integrity` era insatisfacible para un catálogo mensual

**Sprint S1 · Estado: corregido · Impacto: BAJO**

La verificación exigía que el índice del CSV alcanzara `FRED_END_DATE =
2016-12-31`. Una serie mensual se sella el día 1 del mes, así que su índice
máximo es `2016-12-01` y **nunca podía cumplir la condición**. La comprobación
solo pasaba de rebote, cuando el catálogo extendido aportaba series de
frecuencia diaria que sí llegan a fin de mes.

**Qué se hizo:** la cobertura se compara a granularidad mensual
(`to_period("M")`), no de fecha exacta.

---

## H-05 · Bug real en `etl_census.py`: `time` en el parámetro `get` bloqueaba la API

**Sprint S2 · Estado: corregido · Impacto: ALTO**

La causa de que Census nunca respondiera **no era la falta de clave** (H-02): era
que `fetch_marts` enviaba `time` dentro de la lista `get`, y la API responde
`HTTP 400 unknown variable 'time'` porque `time` es un predicado de rango, no una
variable a proyectar. Con clave válida y sin el bug, la API responde `HTTP 200`
con JSON válido.

Al arreglarlo aparecieron dos problemas adicionales en la categoría usada hasta
entonces:

- **`4400A` no existe** en el endpoint de series de tiempo de MARTS — la API la
  rechaza igual que rechazaba `time`, por una razón distinta.
- **`44000` (Retail Trade total) es numéricamente idéntica a `fred_RSXFS`**
  (correlación 1,0000, diferencia exacta 0): es la misma cifra redistribuida por
  dos canales. Usarla junto a `RSXFS` en el vector macro sería colinealidad
  perfecta sin aportar señal.

**Decisión tomada con el tesista:** sustituir la categoría única `44000` por tres
categorías alineadas a la jerarquía de categorías del M5 — `4451` (Grocery
Stores → FOODS), `452` (General Merchandise Stores → HOUSEHOLD / formato tipo
Walmart) y `722` (Food Services and Drinking Places, sustituto de comer fuera).
El feature store pasa de 40 a **42 columnas** (20 `fred_*` + 3 `census_*`, antes
1 `census_*`).

**Verificación:** nuevo test de procedencia que confirma `census_44000 ≡
fred_RSXFS`, evidencia auditable de la cadena de redistribución que afirma el
§4.2 del plan y justifica por escrito por qué `44000` se descarta como
covariable. `data/raw/census/provenance.json` confirma en disco, tras
`python -m src.data.etl_census --force`:

```json
{
  "source": "census_api",
  "requested_categories": ["4451", "452", "722"],
  "columns_match_requested_catalog": true
}
```

Cierra **H-02** (la clave por sí sola no bastaba: sin este arreglo, la API con
clave válida seguía cayendo al fallback FRED).

**Actualización 2026-09-26:** este arreglo (`4451`/`452`/`722` alineadas al
M5) fue el último trabajo útil sobre Census: en la selección MI/CCF de S2 las
tres series terminaron `excluded_not_significant` (H-08) y en S3 (H-10) el bug
de nombrado que las afectaba resultó, además, latente para ellas. Census se
retiró del alcance del proyecto — `etl_census.py`, sus tests y
`data/raw/census/` fueron eliminados. Resultado negativo documentado para el
Cap. 3/4 y RQ3. Ver D-22.

---

## H-06 · Subset dev documentado en D-05 pero ausente en disco (cerrado)

**Sprint S1 (documentado) → S2 (corregido) · Estado: cerrado · Impacto: MEDIO**

Una auditoría previa a S2 encontró que `m5_long_dev/` y `feature_store_dev/` — el
subset `FOODS_3` de la contingencia R06 (D-05) — estaban declarados como
disponibles en D-05, PROJECT_REFERENCE, README y el informe al director, pero
**no existían en disco**: la mitigación de R06 estaba documentada pero nunca se
había ejecutado.

**Qué se hizo:** se corrieron `make etl-m5-dev && make feature-store-dev`. Al
cierre de S2, `ls data/processed/` confirma `m5_long_dev/` y `feature_store_dev/`
junto a `features_final_dev/` (el subset dev de la capa gold, construido con
`python -m src.features.build_features --dev`). El riesgo R06 queda mitigado en
la práctica, no solo en el papel.

---

## H-07 · El n efectivo de la selección macro (MI/CCF) es 48 meses, no 59 M filas

**Sprint S2 · Estado: documentado y resuelto en el diseño · Impacto: ALTO**

Las covariables macro son nacionales y mensuales: en el rango de train cada
columna `fred_*`/`census_*` toma como máximo un valor distinto por mes.
Computar mutual information o cross-correlation contra 43,7 M filas de SKU×día
es pseudo-replicación — el n efectivo real es el número de meses, no de filas.
`results/macro_feature_selection.json` registra `"n_months": 48` (todo el rango
de train 2011-01 → 2014-12, agregado a 16 series jerárquicas: nacional, por
estado, por categoría y estado×categoría — niveles 1, 3, 4 y 5 de la jerarquía
oficial del M5). El comentario original en `src/config.py` estimaba "~47"; el
valor calculado y persistido en el artefacto es **48**, la cifra que debe
citarse en el Cap. 4.

Con ese n, la varianza del estimador KSG de MI es alta, así que la selección se
estabiliza por **frecuencia de aparición en un moving block bootstrap** (200
réplicas, bloques de 12 meses — un bootstrap i.i.d. sobre una serie de tiempo
mensual sería inválido) y se filtra con un test de permutación por bloques (400
repeticiones, α=0,05, sin corrección por comparaciones múltiples, declarada como
limitación). La transformación primaria es YoY
(`log(x_t) − log(x_{t−12})`), que elimina tendencia y estacionalidad anual a la
vez (código de transformación FRED-MD, McCracken & Ng 2020); `level` y `dlog`
quedan como diagnóstico y robustez.

**Consecuencia:** todo p-valor, ranking de MI y frecuencia de selección
reportados en el Cap. 4 deben citarse con n=48, nunca con el tamaño de fila del
feature store.

---

## H-08 · Config. C (top-10 por MI) solo obtiene 2 covariables de las 10 esperadas

**Sprint S2 · Estado: hallazgo documentado, requiere validación del director ·
Impacto: ALTO para RQ3**

`MACRO_TOP_K = 10` fija el tamaño nominal de la Config. C del §4.4 del plan
maestro (top-10 indicadores por MI). El resultado real, persistido en
`results/macro_feature_selection.json` bajo `config_c_columns` y
`config_c_deficit`, es que solo **2** indicadores superan el criterio conjunto
de significancia (permutación, α=0,05) y elegibilidad: `fred_TOTALSL` y
`fred_UNRATE`.

De los 23 indicadores candidatos (20 `fred_*` + 3 `census_*`):

- **7 tienen MI ≈ 0** sobre train (`fred_CPIAUCSL`, `fred_DCOILWTICO`,
  `fred_DTWEXBGS`, `fred_HOUST`, `fred_PPIFIS`, `fred_UMCSENT`,
  `fred_USEPUINDXD`) — el estimador KSG los recorta a cero.
- **14 más** (incluidas las 3 `census_marts_*`) no superan el test de
  significancia por permutación con n=48.

**Esto no es un fallo del pipeline** — el propio artefacto lo documenta como
`config_c_deficit` con la lista completa de exclusiones y su motivo — sino una
limitación real de la Config. C tal como está especificada: con un n efectivo de
48 meses (H-07), la mayoría de los 23 indicadores no tiene señal
estadísticamente distinguible del ruido. **Debe comunicarse al director antes de
S3**, porque determina cuántas covariables macro entran efectivamente al
tratamiento "top-K por MI" del TFT — 2, no 10 — y puede requerir replantear la
Config. C (p. ej. relajar el umbral de significancia, documentar explícitamente
un top-2, o sustituir el criterio de selección).

**Actualización 2026-09-26:** de los 23 candidatos originales, los 3
`census_marts_*` fueron parte de los 14 que no superaban el test de
significancia — ninguno llegó a entrar en Config. C. Census se retiró por
completo del alcance (ver D-22), así que el universo de candidatos pasa de 23
a 20 (solo `fred_*`); el deficit de Config. C **no cambia**: siguen siendo
`fred_TOTALSL` y `fred_UNRATE`, 2 de 10. `config_c_deficit` queda inalterado
en `results/macro_feature_selection.json`.

---

## H-09 · Las covariables macro no están disponibles en el origen de un pronóstico a h=28

**Sprint S3 · Estado: corregido · Impacto: ALTO · Requiere validación del director**

`FRED_ALIGN_LAG_MONTHS = 1` garantiza que el dato de la fecha `t` venga de
`mes(t) − 1`: eso es CAUSAL respecto de `t`, y es lo que `src/data/align.py`
asegura (D-02). Pero no basta en un pronóstico DIRECTO a h=28.

Verificado sobre el artefacto real: `date = 2015-01-25` →
`macro_source_month = 2014-12-01`; `date = 2015-02-12` →
`macro_source_month = 2015-01-01`. Desde un origen `T = 2015-01-15`, el
horizonte cubre 2015-01-16 .. 2015-02-12; los días de febrero reciben macro
de enero-2015, que por la propia regla del proyecto solo se publica el
2015-02-01, **después del origen**. Aproximadamente la mitad de los días del
horizonte estaban afectados.

Las 46 columnas macro derivadas están etiquetadas `family="known"` en
`src/features/registry.py::macro_derived_specs`, y
`_HORIZON_EXEMPT_FAMILIES = ("known", "mask")` en `src/features/temporal.py`
las exime de `assert_horizon_safe`. Es **el mismo error conceptual que D-12
corrigió para `sales_lag_*`**, que quedó sin corregir para la capa macro — y
afecta justo al brazo de tratamiento de H₁, es decir, al riesgo R07.

**Qué se hizo:** nueva constante `MACRO_MODEL_LAG_MONTHS = 2` aplicada en
`src/models/dataset.py::apply_macro_model_lag` al ensamblar el dataset de
modelado. Garantía: para todo `t ≤ T + 28` se cumple `mes(t) ≤ mes(T) + 1`,
luego `mes(t) − 2 ≤ mes(T) − 1`, que es exactamente lo publicado en `T`.
**No requiere reconstruir `features_final/`**. La columna
`macro_source_month` se actualiza al nuevo valor para que la ausencia de
fuga sea auditable sobre el frame ensamblado, mismo principio que D-02.

**Verificación:** par de tests discriminantes en
`tests/test_dataset.py::TestMacroModelLagDiscriminant` — uno pasa con el
arreglo y el otro, el mismo aserto sobre el frame sin corregir, **falla**
(`DatasetError`, ventana de validación #2, origen 2015-01-29). Sin ese
segundo test el primero no demostraría nada.

**Por qué el director debe validarlo:** es un cambio de especificación
respecto del §4.3 del plan maestro, endurece el criterio de disponibilidad
macro y debe declararse en el Cap. 3 junto a D-03.

---

## H-10 · Columnas Census fantasma dejaban la Config. B sin su fuente independiente de FRED

**Sprint S3 · Estado: corregido · Impacto: ALTO**

El nombre canónico de las columnas Census se construye en **dos pasos y dos
módulos**: `src/data/etl_census.py` renombra a `marts_{código}` y después
`align.monthly_to_daily(prefix=CENSUS_COLUMN_PREFIX)` antepone `census_`. El
nombre real es por tanto `census_marts_4451`, con infijo.

Dos módulos reconstruían el nombre a mano omitiendo el infijo
(`census_4451`): `src/models/dataset.py::_all_raw_macro_columns` y
`src/features/macro_selection.py::verify_selection_integrity`. Consecuencia
en el primero: la Config. B declaraba 82 columnas y `load_modeling_frame`
entregaba 76, porque descartaba **en silencio** las que no existían. La
Config. B es el brazo de tratamiento de H₁ y se habría entrenado sin las 3
series del Census — exactamente las que H-05 añadió para que el vector
macro tuviera una fuente independiente de FRED.

El defecto no se parecía a un fallo: no lanzaba, no dejaba nulos, solo
devolvía menos columnas. Se destapó al correr `--dev --config B`, que falló
con `ColumnNotFoundError` al intentar castear la columna inexistente.

**Qué se hizo:** corregido el nombrado en ambos módulos. Además,
`load_modeling_frame` ahora **lanza `DatasetError`** si una configuración
pide una columna que el artefacto no tiene, en vez de descartarla: una
columna declarada y ausente es siempre un error, porque significa que el
modelo entrenaría sin una covariable que el diseño experimental declara como
parte de su tratamiento. Tests en
`tests/test_dataset.py::TestDeclaredColumnsExistInTheArtifact`, comparando
contra el **artefacto real** (comparar dos listas generadas por la misma
regla equivocada habría pasado igual) más un test discriminante con una
columna fantasma inyectada.

En `macro_selection.py` el defecto estaba **latente**: hoy ninguna columna
Census entra en la Config. C (ver H-08), así que la verificación nunca llegó
a marcar un falso error.

**Actualización 2026-09-26:** Census fue retirado del alcance del proyecto
(negative result — no aportó señal única sobre FRED en la selección MI/CCF de
S2). Las columnas `census_marts_*` que este hallazgo protegía dejaron de
existir: Config. B pasa de 82 a **76** columnas declaradas (ver D-22); el
`DatasetError` estricto que este hallazgo introdujo en `load_modeling_frame`
sigue siendo la salvaguarda correcta para cualquier futura columna declarada
y ausente del artefacto.

---

## H-11 · `is_active` no es el denominador oficial del WRMSSE (la documentación afirmaba que sí)

**Sprint S3 · Estado: corregido · Impacto: MEDIO**

`docs/feature_catalog.md` (línea ~177) y el docstring de `FLAG_SPECS` en
`src/features/registry.py` afirman que `is_active` *"coincide con el
denominador oficial del WRMSSE del M5, que arranca en la primera venta
observada"*. **Es falso**: `is_active` se deriva del primer `sell_price` no
nulo, no de la primera venta.

Medición sobre train (2011-01-29 → 2014-12-31), 30.490 series:

- coincide con el primer `sell_price` no nulo en 29.584 series;
- coincide con la **primera venta no nula** en solo **10.004 (32,8%)**;
- 19.537 series (64%) activan `is_active` ANTES de su primera venta; nunca
  después. Sobre esas 19.537 el adelanto tiene **mediana 3 días y media
  3,97**, con **máximo 1.204 días**; medido sobre las 29.541 series con gap
  definido —incluyendo las 10.004 sin adelanto— la mediana es 2 y la media
  2,62. Las dos cifras son correctas y miden cosas distintas
  (condicional vs. incondicional): al citarlas en el Cap. 4 hay que decir
  cuál de las dos poblaciones se está describiendo, porque atribuir la media
  incondicional al subconjunto subestima el adelanto en un 34%;
- 949 series no registran ninguna venta en train.

**Qué se hizo:** `src/evaluation/metrics.py::compute_scales` calcula la
escala **desde la primera venta no nula**, no desde `is_active`. Test
discriminante que demuestra que las dos definiciones dan escalas distintas.
`is_active` se sigue usando para filtrar filas de entrenamiento (D-13), que
es un uso distinto. **Corrige la afirmación del catálogo en el texto de
H-11**, señalando que `docs/feature_catalog.md` y el docstring de
`registry.py` quedan pendientes de regenerar/corregir.

*(Anotación, 2026-10-15: cerrado. El rationale de `is_active` en
`src/features/registry.py` ahora dice que NO es el denominador oficial y
remite a `metrics.py`; `docs/feature_catalog.md` se regeneró con
`make feature-catalog`. `tests/test_catalog.py` y `tests/test_registry.py`
pasan.)*

---

## H-12 · Desbordamiento de Int16 al calcular la escala del RMSSE

**Sprint S3 · Estado: corregido · Impacto: ALTO si no se hubiera detectado**

`sales` es `pl.Int16` en `features_final`. Calcular
`(sales − sales.shift(1))²` en aritmética Int16 **desborda en silencio**
para diferencias > 181 y produce escalas NEGATIVAS — una media de cuadrados
negativa. Reproducido: la primera implementación daba `min = −43,96`. Con
cast a `Float64` la distribución es sana: mediana 1,6157, máximo 5.867,85.

**Qué se hizo:** cast explícito a `Float64` antes de restar y elevar al
cuadrado, más test de regresión con un salto 0 → 400 que verifica la forma
cerrada. Lección transferible: un tipo estrecho elegido para ahorrar memoria
en la capa de datos se convierte en un bug numérico silencioso en la capa de
métricas.

---

## H-13 · mlflow 3.15.1 rechaza el backend de ficheros sin una variable de entorno

**Sprint S3 · Estado: corregido · Impacto: ALTO**

`mlflow==3.15.1` (pinneado en `environment.yml`) pone el backend de sistema
de ficheros —`./mlruns`, que es el valor por defecto de
`MLFLOW_TRACKING_URI`— en "maintenance mode": `FileStore.__init__` lanza
`MlflowException` salvo que esté definida `MLFLOW_ALLOW_FILE_STORE=true`.
Sin el arreglo, **toda** llamada a `start_baseline_run` fallaba, incluido el
CLI real. Corregido con
`os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")` en
`src/evaluation/tracking.py`.

---

## H-14 · `make baselines-all` entrenaba dos veces y el SHAP se calculaba sobre la Config. A

**Sprint S3 (corregido 2026-09-26) · Estado: corregido · Impacto: ALTO para RQ3**

Dos defectos en el `Makefile`, detectados al preparar la ejecución en el
servidor:

1. **Doble entrenamiento.** `baselines-all` encadenaba `baselines-stats` y
   `baselines-lgbm` además de `baselines`. Como `baselines`
   (`src.models.run_baselines`) ya ejecuta las 6 combinaciones de
   `RUN_MATRIX` (D-23), `SeasonalNaive` y LightGBM Config. A se entrenaban
   dos veces.
2. **SHAP sobre la configuración equivocada.** `shap-analysis` corría
   `baseline_lgbm --shap` con la configuración por defecto, **Config. A**,
   que **no tiene ninguna columna macro**: su SHAP no puede decir nada sobre
   la importancia de las covariables macro, que es justo la evidencia que
   RQ3 necesita. Además, sin `--force`, si el booster de Config. A ya
   existía en disco el comando **salía sin calcular nada**, en silencio.

**Qué se hizo:** `baselines-all` encadena ahora solo
`wrmsse-weights baselines shap-analysis`, y `shap-analysis` ejecuta
`python -m src.models.baseline_lgbm --config B --shap --force`.

**Consecuencia:** el `results/shap_baseline_lgbm.csv` existente se calculó
sobre la Config. A. **No debe extraerse de él ninguna conclusión sobre la
importancia de las variables macro**; hay que regenerarlo (Config. B,
forzado) antes de usarlo para RQ3.

**Estimación de tiempo en servidor para el bloque baseline completo:**
~1-1,5 h (`SeasonalNaive` ≈0,65 h + 5 runs de LightGBM + 1 re-entrenamiento
de Config. B para SHAP). **Superada por la medición real: ver H-17** (el run
completo tardó ~22 min en total, no 1-1,5 h).

---

## H-15 · El early stopping de LightGBM usa las mismas ventanas de validación sobre las que se reporta el WRMSSE

**Sprint S3 (detectado 2026-10-03) · Estado: documentado, acción para S4 ·
Impacto: MEDIO**

En `src/models/baseline_lgbm.py` el early stopping
(`LGBM_EARLY_STOPPING_ROUNDS=100`, `LGBM_NUM_BOOST_ROUND=2000`) monitoriza el
frame de validación filtrado a las mismas 13 `validation_windows()` sobre las
que luego se reporta el WRMSSE de validación 2015. El número de árboles
(136, 133, 114, 312, 331 según la corrida) se elige por tanto mirando el mismo
conjunto con el que se mide el resultado.

**Consecuencia:** el WRMSSE de validación reportado es **optimista** (sesgo de
selección). El sesgo es del mismo mecanismo para A, B y C —mismos
hiperparámetros, misma regla de parada (D-19)—, así que **no inclina el
[GATE] a favor de ninguna configuración**, aunque sí infla el nivel absoluto
de todas las cifras. Es aceptable bajo D-21: la validación 2015 funciona como
conjunto de HPO/selección, y H₁ se prueba sobre test 2016, que S3 no toca.

**Acción para S4:** separar el holdout de early stopping/HPO del holdout de
reporte (p. ej. parar sobre una parte de las ventanas o sobre un tramo
anterior) y reportar las cifras finales de la comparación TFT_A vs. TFT_B
únicamente sobre test. Declarar el sesgo en el Cap. 3 al presentar los
baselines.

---

## H-16 · El [GATE] de S3 no generaliza de dev a full: NO CUMPLE sobre el M5 completo

**Sprint S3 (run completo 2026-10-03) · Estado: resultado definitivo,
interpretación abierta · Impacto: ALTO para H₁ y RQ3**

El run baseline completo (30.490 series, 13 orígenes de validación 2015,
servidor universitario, commit `e718a2f`, importado en `d4121df`) arroja:

| model | config | objective | WRMSSE | árboles |
|---|---|---|---:|---:|
| lightgbm | A | tweedie | 0,653950 | 136 |
| lightgbm | B | tweedie | 0,664427 | 133 |
| lightgbm | C | tweedie | 0,669796 | 114 |
| lightgbm | B | regression | 0,680849 | 312 |
| lightgbm | A | regression | 0,688059 | 331 |
| SeasonalNaive | – | – | 1,018983 | – |

**[GATE] NO CUMPLE:** con objetivo tweedie, B es **+1,60% peor** que A y C es
**+2,42% peor** que A. En dev (`FOODS_3`) el gate CUMPLÍA (A 0,284674; B
0,267350, −6,1%; C 0,261044, −8,3%): el resultado **no generaliza del
subset al M5 completo**. Con objetivo regression el signo se invierte: B
mejora a A en **−1,05%** (0,680849 vs. 0,688059). El signo del efecto de la
macro depende, pues, del objetivo, y su magnitud es pequeña en ambos casos.

**Delta por nivel (tweedie, B vs. A / C vs. A, positivo = peor):**

| Nivel | B vs. A | C vs. A |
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

La macro empeora sobre todo los **niveles agregados** (L1-L7) y es neutra en
los niveles bottom (L10-L12). Es coherente con que las covariables son
nacionales y mensuales: el efecto, positivo o negativo, se concentra donde la
señal agregada pesa más.

**SHAP (Config. B, reentrenada con `--force`, H-14):** las 40 columnas macro
suman apenas **3,21%** del |SHAP| medio total; la primera macro aparece en el
puesto 21 (`fred_TOTALSL_yoy`), seguida de `fred_M2SL_yoy`. El top global lo
ocupan `sales_roll_mean_28_h28`, `item_id` y `dept_id`. La macro es una
contribución marginal al modelo.

**Hipótesis (NO concluida, sin contraste todavía):** las columnas `fred_*_z`
de series con tendencia quedan fuera del rango de entrenamiento en 2015, y
los árboles las utilizan como proxy del tiempo sin poder extrapolar,
degradando el pronóstico en validación. Es coherente con que el patrón se
concentre en niveles agregados y con la inversión de signo bajo regression,
pero no se ha probado (p. ej. una ablación que retire solo los `_z`). Debe tratarse como
hipótesis de trabajo, no como explicación.

**Relación con H-07/H-08:** con n efectivo de 48 meses la selección macro
tiene poca potencia (H-07) y solo 2 de 10 covariables superan el filtro
(H-08); que el vector completo (B) o el curado (C) no mejoren en el M5
completo es consistente con esa limitación, y C (solo 2 covariables) queda
**peor** que B en el agregado.

**No es un error del pipeline:** es un *null finding* en el sentido del riesgo
R04 del plan, y el propio orquestador (`run_baselines.py`) lo trata como
resultado publicable. Debe reportarse tal cual en el Cap. 4, junto con el
contraste dev/full. Tratamiento propuesto en D-24; la significancia del
gate se cierra con el bootstrap de D-25.

---

## H-17 · El presupuesto de cómputo y memoria de S3 estaba sobreestimado

**Sprint S3 (medido 2026-10-03) · Estado: cerrado · Impacto: MEDIO**

Run completo en el servidor universitario (host `4a57c1060526`, commit
`e718a2f`, `run_pipeline.sh all`):

| Concepto | Estimado | Medido |
|---|---|---|
| `data` (datos ya presentes) | ~1 min + descarga | 16 s |
| `features` | minutos | 78 s |
| SeasonalNaive (13 orígenes) | ~0,65 h | 138,9 s (~5 s por origen) |
| LightGBM, entrenamiento por run | 5-10 min | 98-183 s |
| `baselines` completo | ~1-1,5 h | 1.210 s (~20 min) |
| **Total `all`** | ~1-2 h | **~22 min** |

**Picos de RAM (LightGBM, 25.858.908 filas de train):** A/tweedie 16,3 GB;
B/tweedie 24,2 GB; C/tweedie 19,3 GB; A/regression 21,1 GB; B/regression
30,5 GB; reentrenamiento de B para SHAP 22,6 GB. **Máximo medido 30,5 GB**
frente a la extrapolación previa de ~50-52 GB (hecha a partir de 13,9 GB
sobre 6,9 M filas de dev, que no escala linealmente).

**Consecuencia:** el requisito de RAM para S1-S3 se corrige de ≥64 GB a
**≥40 GB recomendados** (pico 30,5 GB más margen). La palanca de recortar
13→4 orígenes de validación (R06) deja de ser necesaria para S3. **La
memoria y el tiempo de S4 (TFT, GPU) no se pueden inferir de estas cifras y
se miden aparte**: el cuello de botella pasa a ser la GPU, no la RAM.

---

## H-18 · Los pronósticos por serie no viajan en el tarball del servidor y dev/full comparten nombre de archivo

**Sprint S3 (detectado 2026-10-03) · Estado: RESUELTO (2026-10-04) · Impacto:
MEDIO**

Los pronósticos por serie y ventana se escriben en
`data/processed/forecasts/lgbm_{config}_{objective}_val.parquet`
(`FORECASTS_DIR` en `src/config.py`). `scripts/server/pack_results.sh`
empaqueta `results/` (lista explícita + `macro_*`), `logs/`, `models/` y
`mlruns/`, pero **no** `data/processed/forecasts/`. Además, dev y full usan
**el mismo nombre de archivo**: traer los del servidor al directorio local
sobrescribiría los de dev (o viceversa) sin aviso.

**Consecuencia:** el `make import-results` de `d4121df` trajo las métricas
agregadas pero no los pronósticos por serie; sin ellos no se puede aplicar el
bootstrap pareado (D-25), que remuestrea contribuciones por serie.

**Acción:** añadir `data/processed/forecasts/` a `pack_results.sh` (o, como
mínimo, sufijar los dev con `_dev`) y traer los del run full **antes** de
aplicar el bootstrap. Mientras tanto, procedimiento manual en
`docs/SERVIDOR.md` (traerlos a un directorio aparte, `forecasts_full/`;
*anotación 2026-10-10: esa ruta ya no existe, hoy es
`data/processed/forecasts/`*).

**Resolución (2026-10-04):**

- `src/models/baseline_lgbm.py` incorpora `artifact_paths(config, objective,
  dev)`: en dev el booster es `models/lgbm_{c}_{o}_dev.txt` y los pronósticos
  van a `data/processed/forecasts_dev/` (el mismo directorio que ya usaba
  `baseline_stats.py`); en full siguen en `models/lgbm_{c}_{o}.txt` y
  `data/processed/forecasts/`. Dev y full ya no se pisan.
- `scripts/server/pack_results.sh` empaqueta ahora `data/processed/forecasts/`
  (~80-90 MB por run de LightGBM) y `scripts/import_results.sh` lo extrae en su
  sitio. Ya no hace falta el `scp` manual; queda solo como recuperación del run
  del 3-oct (ya realizada).
- En local se reorganizó: los pronósticos dev del 26-sep pasaron a
  `data/processed/forecasts_dev/` y los full del servidor, de `forecasts_full/`
  a `data/processed/forecasts/` (la carpeta `forecasts_full/` ya no existe y se
  quitó de `.gitignore`).
- `src/evaluation/bootstrap.py` usa por defecto `FORECASTS_DIR`
  (`data/processed/forecasts`); Makefile `FORECASTS ?= data/processed/forecasts`.
  Re-ejecutado: mismo resultado (diferencias < 1e-15).

---

## H-19 · `make shap-analysis` sobrescribe el run B/tweedie con un reentrenamiento no idéntico

**Sprint S3 (detectado 2026-10-03, al correr el bootstrap) · Hallazgo de
reproducibilidad**

La verificación de consistencia de `src/evaluation/bootstrap.py` falló sobre
`forecasts_full/lgbm_B_tweedie_val.parquet`: su WRMSSE recalculado es
**0,665709**, no el **0,664427** de `results/baseline_results.csv`. Causa,
confirmada en `logs/baselines_20261003_050813.log`: `shap-analysis` corre
`baseline_lgbm --config B --shap --force`, que reentrena B/tweedie y
**sobrescribe** tanto el parquet de pronósticos como `models/lgbm_B_tweedie.txt`;
ese reentrenamiento dio 0,665709 con la misma configuración y la misma semilla.
El comentario del Makefile afirmaba que el reentrenamiento era determinista:
es falso (LightGBM multihilo con `bagging`/`feature_fraction` no garantiza
resultados idénticos entre ejecuciones sin `deterministic=True`).

**Consecuencias:**

- Los artefactos de B/tweedie en disco (pronósticos, booster, SHAP) corresponden
  al run de SHAP, no a la fila del CSV. El SHAP sigue siendo válido para RQ3
  (es un modelo B/tweedie legítimo); el bootstrap se corrió sobre ese mismo
  run con `--allow-mismatch B/tweedie`, que deja la discrepancia registrada en
  `results/bootstrap_lgbm_val.json` (`csv_wrmsse_mismatch`).
- **Dato útil:** la variabilidad entre ejecuciones de la misma configuración es
  |0,665709 − 0,664427| = 0,0013 (0,19%) — un orden de magnitud menor que la
  diferencia A–B (~0,011), pero no despreciable para S4: refuerza correr
  varias semillas por configuración (D-26).
- **Acción (ver Resolución):** que `shap-analysis` no sobrescriba los
  artefactos del run principal y usar `deterministic=True` donde la librería lo
  permita.

**Resolución (2026-10-04):**

- `make shap-analysis` corre ahora `python -m src.models.baseline_lgbm
  --config B --shap-only`: carga el booster existente y calcula SHAP sin
  reentrenar ni sobrescribir booster ni pronósticos.
- `LGBM_PARAMS` en `src/config.py` añade `"deterministic": True,
  "force_row_wise": True` para reproducibilidad entre ejecuciones.
- **Consecuencia a declarar:** un nuevo run de baselines no reproducirá bit a
  bit el CSV actual (generado sin esos parámetros). El CSV del 3-oct sigue
  siendo el resultado oficial de S3, y los artefactos B/tweedie en disco siguen
  siendo los del reentrenamiento SHAP (0,665709) hasta un próximo run.
- Tests: 547 passed, 81,38% de cobertura, flake8 limpio (antes 531 / 81,58%).
  Nuevos: `tests/test_bootstrap.py` (12 tests), `TestArtifactIsolation` y
  `test_lgbm_params_are_deterministic` en `tests/test_baseline_lgbm.py`.

---

## H-20 · Benchmark del TFT en la H200: la validación, no el entrenamiento, domina el coste

**Sprint S4 (2026-10-05) · Hallazgo de cómputo — Fase 3**

Tres corridas de `python -m src.models.tft --config B --seed 1 --max-steps
300` sobre el M5 completo (25.837.315 filas de train, 29.107 series en el
fit, 55 `futr_exog`, 23 `stat_exog`), con `val_check_steps=100` (3
validaciones):

| Corrida | Cambio | Fit | Predict (13 ventanas) | Pico GPU | Pico RAM |
|---|---|---:|---:|---:|---:|
| 1 | defaults de inferencia de `neuralforecast` | 401,8 s | 258,3 s | 22,3 GB | 36,6 GB |
| 2 | `valid_batch_size=512`, `inference_windows_batch_size=4096`, TF32 | 284,0 s | 79,3 s | 29,2 GB | 37,6 GB |
| 3 | = 2, con el cronómetro de validación corregido | 284,4 s | 79,2 s | 29,2 GB | 37,4 GB |

- **Desglose (corrida 3):** 0,312 s/paso de entrenamiento puro; **~64 s por
  validación** (190,8 s / 3), el **67% del fit**. Cada validación recorre
  ~844k ventanas (29.107 series × 29 ventanas del holdout de 56 días) y
  cuesta lo mismo que ~200 pasos de entrenamiento.
- **Causa del coste de la corrida 1:** `neuralforecast` 3.2.1 usa por defecto
  `valid_batch_size = batch_size` (32 series) e `inference_windows_batch_size
  = windows_batch_size`: la validación recorría ~910 lotes muy chicos.
  Ninguno de los dos cambia el modelo: el `val_loss` es una media ponderada
  por número de ventanas (`on_validation_epoch_end`).
- **Reproducibilidad:** las corridas 2 y 3 dieron el mismo WRMSSE (0,954549)
  y el mismo mejor `val_loss` (5,7142): con la misma semilla, el TFT es
  determinista en la H200. La diferencia 1 → 2 (1,0558 → 0,9545) se debe a
  TF32, que cambia levemente la aritmética del entrenamiento y, a 300 pasos,
  mueve mucho el resultado. Esos WRMSSE no tienen lectura de modelo (300
  pasos).
- **Bugs de instrumentación corregidos:** `pasos=None` (se leía
  `trainer.global_step` tras el fit) y `validaciones=0` (`NeuralForecast.fit`
  entrena un `deepcopy` del modelo; el callback leído era el original). Test
  de regresión en `tests/test_tft.py`.
- **El servidor tiene 4 GPUs** (`CUDA_VISIBLE_DEVICES: [0,1,2,3]`), todas
  libres; el TFT usa una (`devices=1`).

**Consecuencia:** D-27.

---

## H-21 · HPO del TFT (Fase 4): el ganador cae en la esquina más cara del espacio; solo `input_size` importa

**Sprint S4 (2026-10-05) · Hallazgo — Fase 4**

Corrida del 2026-10-05 en el servidor universitario: 4 workers (1 por H200)
sobre FOODS_3, Config. A, estudio `tft_A_dev`, TPE + `MedianPruner(
n_startup_trials=5, n_warmup_steps=400)`, ≤1.500 pasos por trial. ~25 min de
pared (fits entre las 02:33 y las 02:57) y 1,43 GPU-h sumando los trials.

- **Trials: 35, no 32.** 21 COMPLETE, 14 PRUNED, 0 FAIL. El exceso de 3 se
  debe a que `MaxTrialsCallback` cuenta trials terminados y los otros workers
  ya tenían un trial en curso cuando se alcanzó el tope; es inocuo. Podas: 11
  en el paso 400 y 3 en el 1.200.
- **Ganador (trial 34):** `hidden_size=128`, `learning_rate=5,59e-4`,
  `dropout=0,042`, `input_size=168`; `val_loss=13,2123` (mejor validación en
  el paso 1.200 de 1.500). Valores en `results/tuning/tft_best_params.json`.
- **Dispersión del `val_loss` de los 21 completos:** media 13,514, desviación
  estándar 0,194, mediana 13,491, rango 13,212–13,884 (IQR 13,398–13,606).
- **Por `input_size` (completos):** 56 → media 13,782 (n=4); 112 → 13,553
  (n=2); 168 → 13,438 (n=15). **Por `hidden_size`:** 32 → 13,657 (n=3); 64 →
  13,543 (n=9); 128 → 13,438 (n=9).
- **Top-3:** trial 34 (13,212), trial 16 (13,231; 128 / 4,57e-4 / 0,047 /
  168) y trial 24 (13,311; 128 / 4,91e-4 / 0,026 / 168). TPE concentró la
  búsqueda: 14 de 35 trials en 128/168.
- **Importancias (fANOVA,** `figures/tft_tuning_param_importances.png`**):**
  `input_size` 0,70; `learning_rate` 0,13; `dropout` 0,13; `hidden_size`
  0,04. *(Anotación, 2026-10-10: el notebook 05 las regeneró desde
  `tft_trials.csv` sin el journal —solo los 21 trials COMPLETE, sin PRUNED—
  y dan `input_size` 0,50; `learning_rate` 0,27; `dropout` 0,17;
  `hidden_size` 0,07. Difieren por la estocasticidad de fANOVA y por no
  incluir los podados; `input_size` domina en ambas. Ver H-24.)*
- **Ruido del objetivo.** El trial 14 (128 / 5,50e-4 / 0,040 / 168,
  prácticamente el mismo punto que el 34) dio 13,422 frente a 13,212: con la
  misma semilla, cambios mínimos de hiperparámetros mueven el `val_loss` ~0,2,
  del orden de la desviación estándar de todo el estudio. El orden dentro de
  la región ganadora (128/168, lr ≈ 4,5–5,6e-4, dropout < 0,05) no es
  resoluble con 1 semilla; la región sí es robusta. El pruner también es
  ruidoso: 6 trials 128/168 se podaron en el paso 400 (los modelos grandes
  arrancan más lento).
- **Bordes del espacio — decisión: NO se amplía.** `hidden_size=128` e
  `input_size=168` son el máximo de sus rejillas; `learning_rate` y `dropout`
  son interiores (dropout cerca del límite inferior 0).
  - `hidden_size`: importancia 0,04, y 256 no cabe en la H200 para la
    Config. B (la memoria escala ~ `windows_batch_size` × `hidden_size` ×
    (`input_size` + 28); 128/168 ya usa 82,9 GB, D-27).
  - `input_size`: es el único parámetro relevante, pero la ganancia es
    decreciente (56→112: −0,23; 112→168: −0,11, ya por debajo del ruido
    ~0,2), y 224 se estima en ~107 GB y ~1,2 s/paso en B (+28% de coste por
    run). El borde de 168 es un borde de viabilidad del diseño (los valores
    de A se congelan para B, D-26), no arbitrario; se declara como limitación
    en el Cap. 3/4.
- **Coste de los runs finales con los ganadores.** Es la esquina más cara
  medida en D-27 (Config. B sobre el M5 completo): 0,92 s/paso, ~139 s por
  validación, 82,9 GB de GPU, ~37,5 GB de RAM por proceso (H-20). Peor caso
  por run de B (3.000 pasos, 15 validaciones): 46 min de entrenamiento + 35
  min de validación ≈ 81 min, más ~3 min de predicción de 13 ventanas
  (estimado escalando los 79 s de H-20 por 139/64). La Config. A (15
  `futr_exog` frente a 55) cuesta menos; se usa B como cota. Frente a los
  defaults (64/112: 0,31 s/paso, 29 GB) el run es ~3× más caro. Cabe una sola
  run de 83 GB por GPU (no caben 2 por H200). 6 runs de validación (A, B × 3
  semillas) en 4 GPU: 2 tandas ≈ ≤3 h de pared, ≤9 GPU-h; el reajuste para
  test (otros 6 runs) cuesta lo mismo, así que el total de S4 es ≤ ~6 h de
  pared y ≤ ~18 GPU-h. Con 4 procesos simultáneos la RAM del host necesita
  ~150 GB: verificar `free -g` en el servidor antes de lanzar. Con 128 GB de
  RAM en el contenedor, la Fase 5 usa 3 procesos en val y 2 en test (D-28).
- **Observación.** El ganador alcanza su mejor `val_loss` en el paso
  1.200–1.400 de 1.500, es decir, aún mejoraba; en el M5 completo
  `max_steps=3.000` con early stopping (paciencia 3) decide.

**Consecuencia:** los valores de `results/tuning/tft_best_params.json` se
congelan para A y B (D-26); `tft._model_params` ya los aplica. Siguiente:
Fase 5 (implementada, ver D-28).

---

## H-22 · [GATE CRÍTICO] de S4: NO CUMPLE — la macro empeora el TFT un 27,5% en validación (y la GPU 2 ocupada)

**Sprint S4 (2026-10-08) · Hallazgo — Fase 5 (validación)**

Runs finales del TFT A y B × semillas 1–3 sobre el M5 completo (29.107 series
en el fit, 13 ventanas de validación de 2015), con los hiperparámetros de
H-21 y el commit `facc77c`. Artefactos: `results/dl_results.csv`,
`tft_gate_val.json`, `bootstrap_tft_val.json`, `tft_val_log_excerpt.txt` y
`nvidia_smi_2026-10-08.txt`.

- **Por semilla (WRMSSE de validación):**

  | Run | WRMSSE | Pasos | Mejor val_loss@paso | s/paso | Pico RAM | Pico GPU | Fit |
  |-----|--------|-------|---------------------|--------|----------|----------|-----|
  | A s1 | 0,8587 | 1.400 | 5,431@800 | 0,156 | 18,7 GB | 25,7 GB | 555 s |
  | A s2 | 0,7068 | 1.800 | 5,623@1.200 | 0,156 | 18,8 GB | 25,7 GB | 714 s |
  | A s3 | 0,7474 | 1.200 | 5,519@600 | 0,157 | 18,8 GB | 25,7 GB | 478 s |
  | B s1 | 1,1254 | 2.000 | 5,469@1.400 | 0,707 | 41,2 GB | 82,9 GB | 2.830 s |
  | B s2 | 1,0212 | 1.600 | 5,462@1.000 | 0,718 | 38,6 GB | 82,9 GB | 2.285 s |
  | B s3 | 0,9612 | 1.400 | 5,526@800 | 0,679 | 38,0 GB | 82,9 GB | 1.921 s |

- **Ensambles (media de 3 semillas):** A 0,73625 (desviación estándar por
  semilla 0,0786) y B 0,93907 (0,0831). El ensamble mejora la media de las
  semillas (A 0,771 → 0,736; B 1,036 → 0,939); en B es mejor que todas las
  semillas, en A queda por detrás de la mejor (s2, 0,707). La varianza de
  semilla del TFT (~0,08) es ~60 veces la de LightGBM (~0,0013, H-19).
  *(Anotación, 2026-10-10: el ~0,0013 de LightGBM es la diferencia absoluta
  entre dos corridas de B/tweedie, 0,665709 frente a 0,664427, no una
  desviación estándar entre semillas; el "~60 veces" es solo un orden de
  magnitud, no una razón medida. Ver H-24.)*
- **[GATE CRÍTICO]: WRMSSE(B) < WRMSSE(A) → NO CUMPLE.** Δ = +0,2028
  (+27,55%). Bootstrap pareado (D-25, B=1.000, semilla 42): IC 95% [+0,1731;
  +0,2327], p unilateral (H₁: B<A) = 1,000, d_z = +0,351. B es
  **significativamente peor** que A (IC enteramente positivo), no solo "sin
  mejora".
- **Por nivel (Δ, B−A):** L1 +0,331, L2 +0,282, L3 +0,255, L4 +0,301, L5
  +0,288, L6 +0,254, L7 +0,237, L8 +0,217, L9 +0,192, L10 +0,044, L11 +0,023,
  L12 +0,009. El daño se concentra en los agregados (L1–L9); a nivel
  SKU-tienda es casi nulo. Mismo patrón que LightGBM (D-25: pérdida en
  L1/L2), pero un orden de magnitud mayor.
- **El early stopping no lo detecta.** El holdout (nov–dic 2014) da un mejor
  `val_loss` de B (5,46–5,53) comparable al de A (5,43–5,62). Hipótesis (sin
  verificar): desplazamiento de distribución de las covariables macro en 2015
  respecto del train, que mueve el nivel de todas las series en la misma
  dirección (sesgo común); el error se suma en los agregados y se diluye en
  el ruido SKU. Diagnóstico sugerido para el Cap. 4 (no cambia el diseño,
  D-24): rango de los z-scores macro de 2015 frente al train y sesgo medio
  pronóstico−real por nivel en A y B. **Diagnosticada después en H-24:
  parcialmente apoyada en validación (solo para el TFT), no sostenida en
  test.**
- **Contexto frente a los baselines de S3 (validación):** LightGBM A tweedie
  0,6540, B tweedie 0,6644, SeasonalNaive 1,0190. El TFT A (0,736) queda
  +12,6% por encima de LightGBM A; el TFT B (0,939) queda entre LightGBM y
  SeasonalNaive. Declarar en el Cap. 4: el TFT no supera al baseline de
  árboles con este presupuesto (HPO en FOODS_3, ≤3.000 pasos).
- **Decisión.** Según D-24/D-28, el NO CUMPLE es un *null finding*
  preregistrado: se sigue a la evaluación única en test 2016 sin cambiar
  covariables ni hiperparámetros. El test se lanzó el 2026-10-08. Pendiente
  de validación del director.
- **Coste real (pared).** La primera tanda tardó 3.098 s (~52 min) para 5 de
  los 6 runs, muy por debajo de la cota de ~3 h de H-21/D-28: el early
  stopping paró entre 1.200 y 2.000 pasos (de 3.000). B costó ~0,70 s/paso
  (frente a 0,92 medido en D-27 para B en la esquina 128/168 con otro estado
  del servidor) y ~140 s por validación.
- **Incidente de la GPU 2.** B s3 falló dos veces con
  `torch.OutOfMemoryError` (intentaba reservar 18,38 GiB; quedaban 4–6 GiB
  libres de 139,8; el proceso usaba ~61–63 GiB). `nvidia-smi`
  (`results/nvidia_smi_2026-10-08.txt`) muestra 71,5 GB ocupados en la GPU
  física 2 sin procesos visibles: memoria de otro usuario o contenedor. No
  era RAM del host (el reintento corrió solo y falló igual). Se resolvió
  corriendo B s3 a mano en la GPU 3 (WRMSSE 0,9612) y relanzando `make tft`
  (idempotente: ensamble B + gate). Mitigación: variable `GPU_IDS` en
  `run_tft.sh` (p. ej. `GPU_IDS="0 1 3"`). El test (2 procesos) usa las GPU 0
  y 1 y no se ve afectado. Además, 3 runs de B simultáneos suman ~123 GB de
  pico de RAM frente a los 128 GB del contenedor: para relanzar la validación
  completa conviene `MAX_PARALLEL=2` o intercalar A y B.

**Consecuencia:** H₁ se evalúa en test (resultado en H-23).

---

## H-23 · Prueba de H₁ en test 2016: se rechaza — la macro empeora el TFT un 24,4%

**Sprint S4 (2026-10-08) · Hallazgo — Fase 5 (test, evaluación única D-21)**

Reajuste del TFT A y B × semillas 1–3 hasta 2015-12-31 (holdout de early
stopping: los últimos 56 días de 2015) y pronóstico de las 5 `test_windows()`
de 2016 (hasta 2016-05-22), `scope="test"`, con los hiperparámetros de H-21 y
el commit `cd4253d`. Evaluación única (centinela de D-21). Artefactos:
`results/test_results.csv`, `baseline_results_test.csv`,
`bootstrap_tft_test.json`, `tft_test_log_excerpt.txt` y
`make_tft_test_tail.txt`.

- **TFT por semilla y ensamble (WRMSSE de test):**

  | Run | WRMSSE | Pasos | Mejor val_loss@paso | Pico RAM |
  |-----|--------|-------|---------------------|----------|
  | A s1 | 0,7442 | 1.600 | 5,529@1.000 | 24,6 GB |
  | A s2 | 0,7945 | 3.000 | 5,452@2.400 | 25,4 GB |
  | A s3 | 0,7117 | 1.600 | 5,539@1.000 | 24,3 GB |
  | **A ensamble** | **0,7068** | | | |
  | B s1 | 1,2355 | 1.400 | 5,535@800 | 50,5 GB |
  | B s2 | 0,8572 | 3.000 | 5,491@2.800 | 49,8 GB |
  | B s3 | 0,8913 | 1.600 | 5,543@1.000 | 45,4 GB |
  | **B ensamble** | **0,8793** | | | |

- **H₁ (bootstrap pareado D-25, B=1.000, semilla 42, ensambles):** Δ =
  WRMSSE(B) − WRMSSE(A) = +0,1725 (+24,41%), IC 95% [+0,1558; +0,1900], p
  unilateral (H₁: B<A) = 1,000, d_z = +0,407. **H₁ se rechaza**: no solo no hay
  mejora, la Config. B es significativamente peor (IC enteramente positivo).
  Δ por nivel: L1 +0,267, L2 +0,226, L3 +0,207, L4 +0,267, L5 +0,259, L6
  +0,220, L7 +0,210, L8 +0,184, L9 +0,163, L10 +0,037, L11 +0,020, L12 +0,010.
  Mismo patrón que en validación (H-22): el daño está en los agregados.
- **Consistencia validación → test.** Δ +27,5% → +24,4%. El orden A<B se
  mantiene en los 3 pares de semillas comparables y en el ensamble. El
  ensamble A en test (0,7068) es mejor que todas sus semillas; el de B
  (0,8793) queda por detrás de B s2 (0,8572). B s1 es la peor semilla en
  validación (1,125) y en test (1,236).
- **Baselines en test** (`results/baseline_results_test.csv`): LightGBM A
  tweedie 0,6461 (mejor modelo), A regression 0,6476, B regression 0,6638, B
  tweedie 0,6744, SeasonalNaive 0,9845. La macro también empeora LightGBM en
  test: B tweedie +4,4% frente a A tweedie (en validación: +1,6%); B
  regression +2,5% frente a A regression (en validación mejoraba −1,05%,
  D-25: el signo se invierte). Bootstrap de LightGBM en test: ver el análisis
  secundario siguiente. El TFT A queda
  +9,4% por encima de LightGBM A tweedie y −28,2% por debajo de SeasonalNaive.
  LightGBM en test usó `num_boost_round` fijo del run de validación
  (136/331/133/312, D-28).
- **Análisis secundario (no preregistrado): bootstrap LightGBM A vs B en
  test** (`results/bootstrap_lgbm_test.json`, B=1.000, semilla 42, commit
  `7754cb7`). Mismo procedimiento que D-25, sobre los pronósticos de test:

  | Objetivo | Δ = WRMSSE(B) − WRMSSE(A) | Δ relativo | IC 95% | p unilateral (B<A) | d_z |
  |----------|---------------------------|-----------:|--------|-------------------:|----:|
  | tweedie | +0,02833 | +4,39% | [+0,02159; +0,03602] | 1,000 | +0,039 |
  | regression | +0,01622 | +2,50% | [+0,01153; +0,02111] | 1,000 | +0,016 |

  Ambas variantes son significativamente **peores** con macro (IC enteramente
  positivo), aunque con efecto pequeño (d_z < 0,05 frente a 0,407 del TFT).
  Δ por nivel: L1 +0,056 (tweedie) y +0,029 (regression); L12 +0,0027 y
  +0,0007: el mismo patrón de agregados > SKU. En validación (D-25) ningún
  contraste era significativo y regression B mejoraba −1,05%: en test el efecto
  se vuelve significativo en ambas variantes. (El campo `significant` del JSON
  es `false` porque solo marca mejora de B bajo H₁, Δ<0; no contradice el IC.
  Su `method` repite el "13 ventanas" erróneo: en test son 5.)
- **Lectura para el Cap. 4/5.** Evidencia convergente en dos familias de
  modelos y dos periodos (validación 2015, test 2016) de que las 40
  covariables FRED (`_z`/`_yoy`, rezago de 2 meses) no aportan y, en el TFT,
  perjudican, con el daño concentrado en los niveles agregados. Hipótesis de
  mecanismo (H-22, sin verificar): desplazamiento de distribución de la macro
  → sesgo común de nivel. R04 se materializa como resultado negativo
  publicable.
- **Coste.** El test tardó ~1 h 54 min de pared (6.865 s; 2 procesos, GPU 0 y
  1). Picos de RAM de 45–50 GB en B y 24–25 GB en A (el smoke estimó 49 GB). A
  s2 y B s2 llegaron al tope de 3.000 pasos con la mejor validación en
  2.400/2.800: limitación a declarar (podrían haber mejorado algo con más
  pasos; afecta a ambas configuraciones).
- **Advertencias.** 24 series de L12 quedan excluidas del WRMSSE de test por
  escala nula (peso renormalizado, como en validación). El IC del bootstrap es
  optimista por la dependencia jerárquica y L1 tiene una sola serie (D-25).
  El campo `method` de `results/bootstrap_tft_test.json` dice "13 ventanas
  apiladas" por error: son 5 ventanas (el texto de `_METHOD` en
  `src/evaluation/bootstrap.py` ya es independiente del número de ventanas; el
  JSON publicado no se regeneró).

**Consecuencia:** S4 queda técnicamente cerrado. Pendiente: validación del
director (D-24 aplicado a S4, H-22/H-23), el diagnóstico de la hipótesis de
mecanismo de H-22 y los notebooks `05_dl_experiments.ipynb` y
`06_macro_shift_diagnostic.ipynb` (PROJECT_REFERENCE §16). *(Actualización
2026-10-10: el diagnóstico está hecho en H-24 y los notebooks escritos, D-29;
queda su ejecución en el servidor.)*

---

## H-24 · Diagnóstico de la hipótesis de H-22: el desplazamiento macro es masivo, pero el sesgo de nivel solo lo explica en parte (validación) y no en test

**Sprint S4 (2026-10-10) · Hallazgo — diagnóstico de solo lectura**

`src/evaluation/macro_shift.py` (CLI `python -m src.evaluation.macro_shift
[--force]`, ~3 min, 7 tests en `tests/test_macro_shift.py`) contrasta la
hipótesis que H-22 dejó sin verificar. No reentrena nada: lee el feature store
y los pronósticos de `data/processed/forecasts/`. Las 40 columnas macro de la
Config. B se miden tal como las ve el modelo (rezago de 2 meses, D-15,
granularidad diaria). Periodos: train 2012-02-01..2014-12-31, validación 2015,
test 2016-01-01..2016-05-22. Artefactos versionados (excepción en
`.gitignore`): `results/macro_shift_ranges.csv`, `macro_shift_bias.csv` y
`macro_shift_summary.json`. Documentado en
`notebooks/06_macro_shift_diagnostic.ipynb`.

- **Desplazamiento (masivo).** Columnas con algún día fuera del rango de train:
  27/40 en validación y 24/40 en test; con |z medio| > 1: 29 y 27; con más del
  50% de los días fuera de rango: 20 y 23. |z medio| máximo: 8,2 en validación
  (`fred_DTWEXBGS_z`) y 12,6 en test (`fred_DTWEXBGS_z`; petróleo −9,5,
  `fred_INDPRO_yoy` −8,2, `fred_ISRATIO_z` +7,5).
- **Sesgo relativo medio (pronóstico − real)/real, global:**

  | Modelo | Validación | Test |
  |--------|-----------:|-----:|
  | TFT A (ensamble) | −3,7% | −5,0% |
  | TFT B (ensamble) | −7,8% | −1,1% |
  | LightGBM A tweedie | +1,9% | −3,3% |
  | LightGBM B tweedie | −2,4% | −4,5% |

  `bias_rel` es **idéntico entre niveles** por identidad matemática (media
  simple de sesgos / media simple de ventas = Σ error / Σ ventas del total en
  cualquier agregación). La señal por nivel está en `bias_mean`,
  `bias2_mse_share` (bias²/MSE) y `frac_pos_bias`.
- **bias²/MSE en L1.** TFT A → B en validación: 0,179 → 0,321, es decir ≈68%
  del MSE de B en L1 **no** es sesgo; en test: A 0,431 frente a B 0,010.
- **Veredicto: hipótesis de H-22 PARCIALMENTE apoyada.** (i) En validación,
  para el TFT, B sesga ~el doble que A y |sesgo B| > |sesgo A| en 10 de 13
  ventanas; en test solo en 1 de 5. (ii) **No sostenida en test**: B sesga
  menos que A (−1,1% frente a −5,0%) y aun así es +24,4% peor (H-23).
  (iii) LightGBM es inconsistente: en test B sesga más que A, en validación
  no. (iv) A también subpronostica: el sesgo negativo es común y no exclusivo
  de la macro. (v) La dispersión entre semillas es del orden de la brecha B−A.
- **Vínculo mensual (exploratorio; n = 17 meses, autocorrelación lag-1 de 0,93,
  sin ajuste por multiplicidad, sin causalidad).** Spearman entre el
  desplazamiento mensual y el sesgo relativo B−A en L1: TFT rho +0,26 (p =
  0,31); LightGBM ±0,64 (p = 0,005), donde el signo cambia entre B−A y |B−A|:
  es un espejo, no dos hallazgos.
- **Cautelas.** El z usa la desviación de train sobre series suavizadas; la
  macro mensual se repite por día (~35 meses efectivos); estar "fuera de
  rango" en series con tendencia no implica por sí solo daño. Quedan fuera de
  las métricas ponderadas 26/116/963 series con escala nula (L10/L11/L12).
- **Mecanismo abierto.** Candidatos **no verificados**: extrapolación del TFT
  a valores nunca vistos de las covariables, varianza de semilla (~0,08) y
  dispersión por serie.
- **Correcciones y anotaciones a hallazgos previos (sin reescribir su texto):**
  (a) la cifra "~0,0013" de varianza de semilla de LightGBM (H-19, H-22, D-26)
  es la diferencia absoluta entre dos corridas de B/tweedie (0,665709 frente a
  0,664427), no una desviación estándar entre semillas; el "~60 veces" de H-22
  es solo un orden de magnitud. (b) `bootstrap_lgbm_val.json` usa el
  B/tweedie reentrenado (0,66571, Δ +1,80%) mientras `baseline_results.csv`
  da 0,66443 (+1,60%): ya cubierto por H-19, solo referencia cruzada. (c) Las
  importancias fANOVA regeneradas desde `tft_trials.csv` en el notebook 05
  (`input_size` 0,50; `learning_rate` 0,27; `dropout` 0,17; `hidden_size`
  0,07; sin journal, solo 21 COMPLETE) difieren de las de H-21 (0,70/0,13/
  0,13/0,04) por estocasticidad y por no incluir PRUNED; `input_size` domina en
  ambas. (d) D-25 y H-19 mencionan `forecasts_full/`; hoy la ruta es
  `data/processed/forecasts/`.

**Consecuencia:** no cambia el diseño (D-24); el test sigue consumido (D-21).
Es material para el Cap. 4 como resultado negativo con mecanismo abierto.

---

## H-25 · El TFT del run full predijo con 112 días de historia aunque el modelo usa `input_size=168` (confirmado el 2026-10-11; efecto sin cuantificar)

**Sprint S4 (2026-10-10; verificado el 2026-10-11) · Hallazgo — detectado en revisión de código, confirmado en código de los commits de los runs y en logs**

`src/models/tft.py::_model_params` aplica `results/tuning/tft_best_params.json`
(H-21: `input_size=168`) al construir el TFT, pero `tft.predict_windows` se
llama sin `input_size` (`tft.py`, línea ~1013) y usa por defecto
`int(input_size or TFT_PARAMS["input_size"])` = **112** (línea ~845). El `df`
que recibe `nf.predict` en cada origen trae entonces 112 días por serie, y
`start_padding_enabled=True` rellena con ceros los 56 días que faltan hasta
168. Si se confirma, en validación y test los dos brazos se habrían predicho
con un historial truncado más 56 ceros al inicio de la ventana de entrada.

- **Alcance:** afecta por igual a A y B (mismo `input_size`, mismo
  relleno), así que no inclina H₁ a priori. Pero el relleno de ceros desplaza
  el escalado `robust` por ventana y puede interactuar con las covariables
  futuras de B de forma distinta que con las de A. Es un candidato más al
  mecanismo abierto de H-24, no una explicación.
- **No se ha verificado** qué valor usaron los runs finales: falta revisar
  los logs (`logs/tft_*`) o las longitudes de los `df` de predicción en el
  servidor. Tampoco se ha cuantificado el efecto.
- **Qué se hizo:** nada en `src/` (el test está consumido, D-21). Los
  notebooks autocontenidos (D-29) predicen con al menos `input_size` + 28 días
  de historia hasta el origen T y declaran la diferencia frente al run full.
- **Pendiente:** confirmar en el servidor; si se confirma, decidir con el
  director si se corrige (`predict_windows(..., input_size=model.input_size)`)
  y se reporta como análisis de sensibilidad sin reabrir el test (D-21/D-24).

> **Cuantificado (ver H-28):** con 168 días, la brecha A/B del TFT baja de
> +27,5% a +11,2% en validación (IC 95% [+0,069; +0,095]) y de +24,4% a +6,3%
> en test (IC 95% [+0,036; +0,047]). B sigue siendo peor en los dos periodos.
> Corregido en `src/` en D-31.

**Verificación (2026-10-11): CONFIRMADO.** Evidencia, toda versionada en el
repo:

1. **El modelo usó 168.** Los 12 logs de los runs finales
   (`logs/tft_val_{A,B}_s{1,2,3}.log`, `logs/tft_test_{A,B}_s{1,2,3}.log`)
   registran `Hiperparámetros tuneados aplicados (Optuna): {..., 'input_size':
   168}`.
2. **La predicción usó 112.** En los dos commits de los runs (`facc77c`,
   validación; `cd4253d`, test), `git show <commit>:src/models/tft.py` muestra
   la llamada `predict_windows(nf, config, windows, dev=dev, split=split)`
   (línea 1013, sin `input_size`) y el valor por defecto
   `int(input_size or TFT_PARAMS["input_size"])` (línea 845), con
   `TFT_PARAMS["input_size"] = 112` en `src/config.py` (línea 394) en ambos
   commits. `_model_params` copia `TFT_PARAMS` y no lo muta, así que el valor
   tuneado no llega a `predict_windows`. `tft_data.window_inputs` recorta el
   `df` a `[T − 111, T]`: 112 días por serie en cada origen.
3. **Qué hace `neuralforecast` 3.2.1 con eso** (misma versión en el servidor y
   en local; `common/_base_model.py`, `_create_windows`, paso `predict`): si la
   historia es más corta que `input_size`, **siempre** rellena con ceros por la
   izquierda hasta 168, con independencia de `start_padding_enabled`, y pone
   `available_mask = 0` en esos 56 pasos. La predicción no falla: por eso nada
   lo delató en los logs.

**Corrección del mecanismo propuesto arriba.** El escalado `robust` **no** se
contamina: `_normalization` calcula la mediana y la MAD con
`available_mask`, es decir, solo sobre los 112 días reales. Lo que sí ocurre es
que la red recibe una ventana de 168 pasos con 56 pasos artificiales: `y` = 0 y
todas las exógenas futuras = 0, escaladas con las estadísticas de la ventana,
o sea `(0 − mediana) / MAD`. Para las 40 columnas macro de B (valores mensuales
casi constantes dentro de 112 días, MAD pequeña) ese valor puede quedar muy
lejos del rango visto en entrenamiento, donde casi todas las ventanas están
completas. **Hipótesis, sin cuantificar:** el relleno afecta a A y B, pero puede
dañar más a B. Es un candidato más al mecanismo de H-24, no una explicación.

**Lo que aporta el subset dev (H-26), con cautela por los factores de
confusión (subset, 600 pasos frente a 3.000, jerarquía propia):** con la
historia corregida (≥ 196 días por serie), la brecha de validación del TFT se
reproduce casi igual (+26,6% frente a +27,5% en full), así que H-25 **no
explica** el daño de la macro en validación. La brecha de test cae de +24,4% a
+3,3%: es compatible con que H-25 agrave el daño en test, pero el dev no
permite atribuirlo.

**Decisión pendiente (director):** el test está consumido (D-21), así que no se
corrige retroactivamente. Una opción es un análisis de sensibilidad declarado
sobre el run full: volver a predecir con `input_size=168` desde los modelos
guardados, sin reentrenar, y reportarlo aparte del resultado preregistrado. La
corrección en `src/` es pasar `input_size=params["input_size"]` (el efectivo de
`_model_params`) a `predict_windows`.

---

## H-26 · Notebooks autocontenidos en `FOODS_3`: el daño de la macro al TFT se reproduce (validación casi igual, test más débil); LightGBM no generaliza ni dentro del dev

**Sprint S4 (ejecución 2026-10-11, servidor) · Hallazgo — resultados dev de los
notebooks 04/05/06 (D-29 revisada)**

Ejecución con `nbconvert` en el servidor (H200), en orden 04 → 05 → 06, más
04b. Commits de resultados: `c3db8b3` (04/04b/05/06) y `c4e1e0b` (00/02/03).
Las salidas están en los propios `.ipynb`; los artefactos, en
`results/notebooks_dev/` (no versionado). **Todas las cifras dev usan la
jerarquía propia de `FOODS_3`** (pesos que suman 1 por nivel). No son
comparables en nivel con el full ni con el 0,2847 del dev anterior (D-29):
solo se comparan el signo, el orden y la significancia.

**Integridad de la ejecución: sin errores.** Pasan todas las verificaciones
internas: anti look-ahead en las 18 ventanas (y el control negativo con rezago
1 falla como debe); nulos de warm-up exactos en las 14 columnas de ventas;
verificación pandas de los rolling; Σw = 1 en los 12 niveles (val y test);
SeasonalNaive con 8.230 × 28 × 13 filas; pronósticos del TFT sin nulos ni
negativos; Config. C idéntica a la del repo (`fred_TOTALSL`, `fred_UNRATE`;
H-08); rangos macro idénticos a H-24 (27/29/20 y 24/27/23 columnas; |z| máx.
8,19 y 12,58).

Avisos, ninguno bloqueante:

- (a) El log de 05 trae 8 avisos `CUDACachingAllocator ... OOM` (pedía 19,7–22,6
  GB con 7–17 GB libres de 150). Son reintentos del asignador tras liberar
  caché, no excepciones, y los 12 runs terminaron. Antes de relanzar conviene
  mirar `nvidia-smi` (H-22) o bajar `inference_windows_batch_size`.
- (b) El mini-HPO dejó 2 trials COMPLETE y 4 PRUNED. Su importancia fANOVA
  (`input_size` 0,61; `dropout` 0,29; `learning_rate` 0,11; `hidden_size`
  0,00) no es interpretable con 2 trials: solo documenta el método. El ganador
  (64 / 7,7e-4 / 0,21 / 112) no se usa (`USE_REPO_HPARAMS=True`).
- (c) Con el early stopping sobre el holdout de nov–dic 2014 (H-15),
  `regression` para muy pronto (51/68 árboles, frente a 331/312 en el full) y
  queda peor que tweedie en validación (0,875 frente a 0,670). El holdout cae
  en temporada navideña, que es atípica.
- (d) La tabla de 04 usa como "val dev del repo" B/tweedie = 0,267350 (H-16),
  mientras 04b lee 0,267206 de `results/baseline_results_dev.csv` en el
  servidor (−6,09% frente a −6,14%; B/regression 0,291706 frente a 0,290945).
  Probablemente el CSV dev se regeneró tras H-19. Es una discrepancia menor de
  referencia y no afecta a ninguna conclusión.
- (e) Detalles cosméticos para la próxima edición: el gate de 05 imprime
  "WRMSSE(B)=0,84590 < WRMSSE(A)=0,66811 → NO CUMPLE", es decir, muestra la
  condición evaluada y no la relación real; 06 imprime `np.int64(1)` en la
  lista de semillas.

**LightGBM (04), WRMSSE:**

| Modelo | Val 2015 | Test 2016 |
|---|---:|---:|
| SeasonalNaive | 1,0163 | 0,9251 |
| A tweedie | 0,6697 | **0,6343** |
| B tweedie | 0,6674 | 0,7807 |
| C tweedie | **0,6180** | 0,7242 |
| A regression | 0,8753 | 0,6853 |
| B regression | 0,8179 | 0,6819 |

- **Validación:** [GATE S3] **CUMPLE** por poco (B −0,34%). El bootstrap no
  encuentra diferencia: Δ −0,0023, IC 95% [−0,0162; +0,0114], p = 0,38. C
  mejora −7,72% (p = 0,001) y B/regression −6,56% (p = 0,001). Por nivel, B
  mejora L1–L9 y empeora L10–L12: **el signo es el opuesto al del full en los
  12 niveles** (H-16), igual que en el dev anterior (04b). La macro aporta el
  2,2% de la ganancia del booster B (full: 3,21% del |SHAP|).
- **Test:** B/tweedie **+23,1%** peor que A, IC 95% [+0,133; +0,160], p =
  1,000. C queda +14,2% y B/regression −0,5%. La mejora de C en validación
  (significativa) desaparece en test: la ganancia macro en validación tampoco
  generaliza **en el tiempo** dentro del mismo subset. Esto refuerza H-16, que
  mostraba que no generaliza de subset a M5.

**TFT (05), ensambles de 3 semillas, 600 pasos, HP de H-21, historia ≥ 196
días (H-25 corregido):**

| | Val A | Val B | Δ% val | IC 95% val | Test A | Test B | Δ% test | IC 95% test | d_z test |
|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| Dev (`FOODS_3`) | 0,6681 | 0,8459 | +26,6 | [+0,159; +0,199] | 0,6118 | 0,6320 | +3,3 | [+0,008; +0,032] | 0,076 |
| Full (H-22/H-23) | 0,7363 | 0,9391 | +27,5 | [+0,173; +0,233] | 0,7068 | 0,8793 | +24,4 | [+0,156; +0,190] | 0,407 |

- **[GATE CRÍTICO]: NO CUMPLE.** H₁ se **rechaza** en test (p = 1,000, IC
  enteramente positivo): mismo veredicto que el full.
- **Δ por nivel (B − A):** positivo en los 12 niveles, tanto en val como en
  test. Media L1–L9 frente a L10–L12: val +0,227 frente a +0,031; test +0,025
  frente a +0,0055. **El patrón de daño concentrado en los agregados se
  reproduce.**
- **Semillas:** desviación típica en val A 0,057 / B 0,061 (full 0,079 /
  0,083). En val los rangos por semilla no se solapan (A 0,694–0,806; B
  0,840–0,962); en test sí se solapan. En val, el ensamble de A es mejor que
  todas sus semillas; el de B (0,8459) queda por detrás de su semilla 2
  (0,8397).
- **TFT A frente a LightGBM A tweedie:** en dev el TFT queda igual o mejor
  (val 0,6681 frente a 0,6697; test 0,6118 frente a 0,6343). En el full quedaba
  peor (+12,6% / +9,4%). No es atribuible a una sola causa: cambian la
  jerarquía, el early stopping de LightGBM (H-15) y la historia de predicción
  del TFT (H-25).
- **Coste:** fit A ~170 s y B ~640 s por semilla (B ×3,8). Validación 43,5
  min, test 42,3 min y mini-HPO 1,8 min: unos 90 min en total, frente a los
  40–50 estimados en `docs/SERVIDOR.md`.

**Diagnóstico macro (06):**

- **Sesgo relativo global (val / test):**

  | Modelo | Dev | Full (H-24) |
  |---|---|---|
  | TFT A | +1,71% / −0,64% | −3,7% / −5,0% |
  | TFT B | −0,85% / −4,09% | −7,8% / −1,1% |
  | LightGBM A | +5,12% / −5,23% | +1,9% / −3,3% |
  | LightGBM B | −4,48% / −10,45% | −2,4% / −4,5% |

- **Hipótesis de H-22 en dev: imagen especular del full.** No se observa en
  val (TFT B sesga menos que A y bias²/MSE en L1 es 0,004 frente a 0,035). Sí
  se observa en test (B −4,09% frente a A −0,64%; bias²/MSE en L1 0,257 frente
  a 0,007; |sesgo B| > |sesgo A| en 4 de 5 ventanas). La dispersión entre
  semillas (sd de las brechas de 7,7 pp en val y 12,3 pp en test) supera la
  brecha del ensamble en los dos periodos.
- **Lectura conjunta dev + full.** En cada corrida hay un periodo en que el
  TFT B es mucho peor que A **sesgando menos**: test en el full, validación en
  dev. En la validación dev, el error de B en L1 es casi todo varianza o forma
  y no nivel (bias²/MSE = 0,004). **El sesgo común de nivel no basta para
  explicar el daño de la macro al TFT**; el mecanismo sigue abierto (H-24).
  Candidatos: extrapolación a covariables fuera de rango, dinámica intra-
  ventana y, en el full, el relleno de H-25.
- **LightGBM: la macro baja el nivel en todas las ventanas.** B − A en L1 es
  negativo en las 18 ventanas (entre −2,9 y −12,2 pp) y en los 17 meses. El
  efecto se parece a un desplazamiento de nivel casi constante hacia abajo. En
  validación compensa la sobreestimación de A (+5,1%) y el agregado mejora; en
  test A ya subestima (−5,2%) y B lo agrava (−10,5%, bias²/MSE en L1 0,774).
  **Esto explica la inversión validación → test de LightGBM en dev**. En el
  full el signo es el mismo y la magnitud menor (val −4,3 pp; test −1,2 pp).
  Es una observación descriptiva: no está contrastada.
- **Vínculo mensual (exploratorio, n = 17):** TFT rho −0,36 (p = 0,15) y
  LightGBM +0,39 (p = 0,12). La asociación de LightGBM del full (|rho| 0,64,
  p = 0,005) **no se replica**.

**Comparación dev frente a full: ¿la macro empeora, sobre todo en los
agregados?**

| Contraste | Dev | Full | ¿Se reproduce? |
|---|---|---|---|
| TFT val | +26,6%*, 12/12 niveles, agregados ≫ SKU | +27,5%*, mismo patrón | **Sí** (magnitud casi idéntica) |
| TFT test | +3,3%*, 12/12 niveles, agregados ≫ SKU | +24,4%*, mismo patrón | **Sí en signo, significancia y patrón**; efecto ~7 veces menor |
| LightGBM tweedie val | −0,34% (n. s.), mejora L1–L9 | +1,60% (n. s.), empeora L1–L9 | No: nulo en ambos, signo por nivel opuesto |
| LightGBM tweedie test | +23,1%* | +4,4%* | **Sí** (más fuerte en dev) |
| LightGBM regression test | −0,5% | +2,5%* | No |

\* IC 95% del bootstrap enteramente positivo (B peor).

**Conclusión.** La implementación independiente de los notebooks (sin `src/`)
reproduce el resultado central de S4: **la macro FRED no mejora al TFT y lo
empeora con significancia, sobre todo en los niveles agregados**, en
validación y en test. También reproduce que en LightGBM el efecto es frágil y
depende del periodo. La débil brecha de test del TFT en dev es compatible con
H-25 pero no lo prueba. El resultado no cambia el diseño (D-24) ni consume
nada del test full (D-21).

---

## H-27 · Reconciliación jerárquica (S5): BU gana en los tres modelos sanos; la reconciliación anula la brecha A/B del TFT sustituyendo sus agregados, no corrigiéndolos

**Sprint S5 (ejecución 2026-10-12, servidor; registrado el 2026-10-13) ·
Hallazgo — resultados del diseño preregistrado D-30**

Runs en el servidor con el commit `37c90cb`: `make reconcile` (validación,
2.677 s, de los que 1.785 s son AutoETS sobre 12.350 series × 13 orígenes) y
`make reconcile-test` (una sola vez, 1.213 s; AutoETS 854 s × 5 orígenes).
`reconcile-check` termina con rc = 0 en los dos splits. Artefactos:
`results/reconciliation_{val,test}.csv`,
`results/bootstrap_reconciliation_{val,test}.json` y
`figures/reconciliation_heatmap_{val,test}.png`. El centinela de test
(`results/reconciliation_test.csv`) ya existe: **el test de S5 está
consumido.**

**Integridad.** BU reproduce el WRMSSE de los parquets oficiales en los 4
modelos y los 2 splits (assert < 1e-9). La única diferencia con las tablas
oficiales es la conocida de H-19: LightGBM B tweedie en validación vale
0,665709 (reentrenamiento de SHAP, el mismo run del bootstrap de S3) y no el
0,664427 de `baseline_results.csv`. En test coincide (0,674401).

**WRMSSE de 12 niveles (M5 completo):**

| Modelo | Split | Base | **BU** | TD | TD_avg | MinT-OLS | MinT-WLS |
|---|---|---:|---:|---:|---:|---:|---:|
| LightGBM A | val | 0,8507 | **0,6539** | 0,8575 | 0,9360 | 0,8404 | 0,7974 |
| LightGBM B | val | 0,8507 | **0,6657** | 0,8566 | 0,9360 | 0,8419 | 0,8015 |
| TFT A | val | 0,8491 | **0,7362** | 0,8482 | 0,9360 | 0,8406 | 0,8112 |
| TFT B | val | 0,8499 | 0,9391 | 0,8483 | 0,9360 | 0,8431 | **0,8187** |
| LightGBM A | test | 0,7841 | **0,6461** | 0,7810 | 0,8138 | 0,7717 | 0,7402 |
| LightGBM B | test | 0,7844 | **0,6744** | 0,7815 | 0,8138 | 0,7725 | 0,7433 |
| TFT A | test | 0,7826 | **0,7068** | 0,7743 | 0,8138 | 0,7730 | 0,7445 |
| TFT B | test | 0,7835 | 0,8793 | 0,7755 | 0,8138 | 0,7740 | **0,7507** |

1. **Regla de selección preregistrada (validación):** BU para LightGBM A,
   LightGBM B y TFT A; MinT-WLS para TFT B (−12,8% frente a su BU, IC 95%
   [−0,146; −0,095]). En test (secundario, D-30 punto 7) el orden se mantiene:
   BU sigue siendo la mejor para los tres primeros y MinT-WLS para TFT B
   (−14,6%, IC [−0,153; −0,101]). La selección no cambia entre periodos.
2. **Frente a BU, ninguna estrategia mejora a LightGBM ni a TFT A.** Todas
   empeoran con IC enteramente positivo, en val y en test (de +5,3% para TFT A
   con MinT-WLS en test a +43,1% para LightGBM A con TD_avg en val). El orden
   entre estrategias es estable: MinT-WLS < MinT-OLS ≈ TD ≈ Base < TD_avg.
3. **Causa: las bases AutoETS agregadas son mucho peores que la suma de la
   hoja.** Con LightGBM A en validación, el WRMSSE de L1 es 0,775 con
   AutoETS frente a 0,396 con BU. Por nivel, MinT-WLS empeora a BU un +38% de
   media en L1–L9 (LightGBM A, val), pero **mejora L10–L12** (−3,1% de media;
   L12 −1,35%, de 0,8264 a 0,8153). El patrón se repite en LightGBM B y en
   test (L10–L12 −2,2% / −2,5%). En los modelos de ML fuertes, la información
   útil de la reconciliación fluye hacia abajo (de los agregados a los SKU), no
   hacia arriba. TD y TD_avg empeoran todos los niveles.
4. **TFT B es el único caso en que reconciliar ayuda**, y es porque su BU es
   malo en los agregados: cualquier estrategia que use las bases AutoETS
   comunes en L1–L9 lo mejora (TD −9,7%, MinT-OLS −10,2%, MinT-WLS −12,8% en
   val; todas con p = 0,001). TD_avg no lo mejora en validación (−0,3%, n. s.)
   y sí en test (−7,4%).
5. **Brecha A/B bajo cada estrategia (análisis (c) de D-30).**

   | Δ% B − A | Base | BU | TD | MinT-OLS | MinT-WLS |
   |---|---:|---:|---:|---:|---:|
   | TFT val | +0,09 | **+27,55** | +0,02 | +0,29 | +0,93 |
   | TFT test | +0,11 | **+24,41** | +0,16 | +0,12 | +0,83 |
   | LightGBM val | −0,01 | +1,80 | −0,10 | +0,18 | +0,51 |
   | LightGBM test | +0,03 | +4,39 | +0,07 | +0,10 | +0,42 |

   (TD_avg es idéntico en los cuatro modelos y su contraste A/B es degenerado.)
   - **B nunca es mejor que A de forma relevante.** El único Δ < 0
     "significativo" es LightGBM TD en validación (−0,10%, p = 0,009, sin
     corrección por multiplicidad sobre 32 contrastes): es despreciable.
     Bajo MinT-OLS y MinT-WLS, B sigue siendo peor que A con IC enteramente
     positivo en los dos splits y los dos modelos.
   - **Lectura según la hipótesis de trabajo de D-30:** la brecha del TFT
     baja de +27,5% a menos del 1% en cuanto L1–L9 dejan de venir de la hoja.
     El daño de la macro vive en los agregados de la suma de la hoja de B, no
     en la hoja misma (L12: 0,8068 frente a 0,8161 en val, +1,2%). **Pero la
     reconciliación no lo corrige: lo sustituye.** TFT B reconciliado con
     MinT-WLS (0,8187 val / 0,7507 test) sigue peor que TFT A con BU (0,7362 /
     0,7068). Si se elige la mejor estrategia de cada brazo, como fija la regla
     preregistrada, B queda +11,2% peor que A en validación y +6,2% en test.
     Este último contraste no es un bootstrap preregistrado; son cifras
     descriptivas.
6. **Coste.** Reconciliar y evaluar las 13 ventanas de validación sobre los
   42.840 nodos cuesta 13–94 s por modelo y estrategia (MinT-OLS es la más
   cara, ~94 s; en test, 5–37 s). AutoETS domina el run: ~135–170 s por
   origen sobre 12.350 series.

**Dev (`FOODS_3`, notebook 07, ejecutado en el servidor).** BU reproduce
04/05 (|Δ| máx. 4,9e-07). En validación, el signo del cambio frente a BU
coincide con el full en 19 de 20 combinaciones, y la regla elige las mismas
estrategias (BU ×3, MinT-WLS para TFT B, −5,8%, p Holm = 0,054). En test solo
coincide en 10 de 20: en dev, el BU de TFT B es bueno (0,632) y el de
LightGBM B es malo (0,781, donde MinT-WLS lo mejora un −10,6%, p Holm =
0,028). Es la misma inversión periodo-dependiente de H-26. Los niveles
absolutos no son comparables (jerarquía propia).

**Conclusión para la disertación (RQ de S5).** Con bases agregadas
estadísticas (AutoETS), la reconciliación no mejora a modelos de ML globales
entrenados en la hoja: su suma bottom-up ya es mejor en los agregados que
cualquier base agregada. MinT-WLS es la mejor estrategia coherente no trivial
y la única que mejora sistemáticamente L10–L12. La reconciliación no rescata
el efecto de la macro: neutraliza la brecha A/B solo porque reemplaza los
agregados de los dos brazos por los mismos. El veredicto de H₁ (H-23) no
cambia.

**Limitaciones declaradas.** (a) Las bases agregadas son solo AutoETS (D-30);
con bases agregadas de ML (por ejemplo, LightGBM entrenado por nivel) el
resultado podría ser otro. Queda fuera del alcance preregistrado. (b)
`wls_var`/`mint_shrink` están excluidos (D-30 punto 3). (c) Los pronósticos
del TFT son los oficiales, con la historia de 112 días de H-25 (ver H-28).

---

## H-28 · Sensibilidad H-25: predecir con 168 días reduce la brecha A/B del TFT de +27,5% a +11,2% (val) y de +24,4% a +6,3% (test); B sigue siendo peor de forma significativa

**Sprint S5 (ejecución 2026-10-12, servidor; registrado el 2026-10-13) ·
Hallazgo — análisis de sensibilidad declarado en D-30 punto 8**

`make tft-h25` (commit `37c90cb`) volvió a predecir los 12 TFT guardados con
`input_size=168`, sin reentrenar, sobre las 13 ventanas de validación.
Pronósticos íntegros (30.490 series × 13 ventanas, sin nulos) en
`data/processed/forecasts/h25/`. Resultados en
`results/h25_sensitivity_val.csv` y `results/h25_bootstrap_val.json`. El
test se corrió después, bajo D-31 (ver la sección **Test 2016** más abajo).
Con 168 días, entre 0 y 1.962 series por
ventana (altas tardías) siguen teniendo menos historia que `input_size` y se
rellenan, como en el run oficial.

| WRMSSE val | s1 | s2 | s3 | Ensamble |
|---|---:|---:|---:|---:|
| A oficial (112 d) | 0,8587 | 0,7068 | 0,7474 | 0,7362 |
| A repredicho (168 d) | 0,8323 | 0,7044 | 0,7361 | **0,7298** (−0,9%) |
| B oficial (112 d) | 1,1254 | 1,0212 | 0,9612 | 0,9391 |
| B repredicho (168 d) | 0,9623 | 0,7940 | 0,8721 | **0,8117** (−13,6%) |

- **La hipótesis de H-25 se confirma en validación:** el relleno daña mucho
  más a B que a A. Las tres semillas de B mejoran entre 0,089 y 0,227; las de
  A, entre 0,002 y 0,026. Es coherente con el mecanismo propuesto: las 40
  columnas macro, casi constantes en 112 días, tienen una MAD pequeña y el
  relleno con ceros queda muy fuera de rango tras el escalado.
- **Brecha A/B (bootstrap pareado, D-25):** con 168 días, Δ = +0,0819
  (**+11,2%**), IC 95% [+0,069; +0,095], p = 1,000, d_z = 0,17. Con el
  oficial era +0,2028 (+27,5%), d_z = 0,35. **H-25 explica el ~60% de la
  brecha de validación**, pero B sigue siendo peor que A con IC enteramente
  positivo: **el veredicto de H₁ no cambia.**
- **Por nivel**, la brecha corregida sigue concentrada en los agregados:
  +0,08–0,13 en L1–L9 frente a +0,002–0,012 en L10–L12. El patrón de H-22 se
  mantiene.
- **Contraste con el dev (H-26).** Con la historia corregida, el dev daba
  +26,6% en validación, casi lo mismo que el full oficial. En el full, la
  corrección baja la brecha a +11,2%. La lectura de H-26 ("H-25 no explica el
  daño en validación") **queda corregida para el full**: allí H-25 explica una
  parte grande, aunque no todo. El dev y el full difieren en subset,
  jerarquía y pasos de entrenamiento, así que la discrepancia no se puede
  atribuir.
- **No cambia S5:** H-27 usa los pronósticos oficiales, como fija D-30. Con
  bases agregadas comunes, la brecha reconciliada ya era < 1%.

**Decisiones (2026-10-13):** las tres preguntas que quedaban abiertas aquí
las resolvió el usuario en **D-31**, pendiente de validación del director:
corregir `predict_windows`, correr el test una sola vez con lectura
preregistrada y presentar H-23 como principal y H-28 como robustez.

**Test 2016 (ejecución 2026-10-14 03:07–03:13 UTC, servidor, commit
`9759b0b`; bajo D-31).** `make tft-h25-test`, una sola vez. El centinela
`results/h25_sensitivity_test.csv` ya existe. Resultados en ese CSV y en
`results/h25_bootstrap_test.json`. En test, ninguna serie tiene menos de 168
días de historia en ningún origen, así que la corrección elimina el relleno
por completo. Coste: 26–33 s por modelo A y 63–71 s por modelo B.

| WRMSSE test | s1 | s2 | s3 | Ensamble |
|---|---:|---:|---:|---:|
| A oficial (112 d) | 0,7442 | 0,7945 | 0,7117 | 0,7068 |
| A repredicho (168 d) | 0,6878 | 0,7409 | 0,6994 | **0,6567** (−7,1%) |
| B oficial (112 d) | 1,2355 | 0,8572 | 0,8913 | 0,8793 |
| B repredicho (168 d) | 0,7311 | 0,8040 | 0,8186 | **0,6983** (−20,6%) |

- **Brecha A/B (bootstrap pareado, D-25):** Δ = +0,0416 (**+6,3%**), IC 95%
  [+0,036; +0,047], p = 1,000, d_z = 0,23. Con el oficial era +0,1725
  (+24,4%), d_z = 0,41. **H-25 explica el ~76% de la brecha de test.**
- **Lectura preregistrada (D-31 punto 3): el IC queda enteramente positivo,
  así que el rechazo de H₁ es robusto al defecto.** Lo que no es robusto es
  la magnitud: el +24,4% de H-23 queda en +6,3% sin el relleno.
- **Por nivel**, la brecha sigue concentrada en los agregados: +0,043–0,071 en
  L1–L9 frente a +0,004–0,014 en L10–L12. El patrón de H-22 se mantiene.
- **Esta vez el relleno también dañaba a A** (−7,1% en test frente a −0,9% en
  val), pero mucho menos que a B. La semilla 1 de B es la más afectada
  (1,2355 → 0,7311).
- **Efecto colateral sobre la comparación con LightGBM:** TFT A repredicho
  queda a +1,6% de LightGBM A tweedie en test (0,6567 frente a 0,6461) y a
  +11,6% en validación (0,7298 frente a 0,6539). Con los pronósticos
  oficiales quedaba a +9,4% / +12,6%. Es descriptivo: no hay bootstrap de esta
  comparación y no es una pregunta preregistrada.

**Conclusión de H-28.** El defecto H-25 inflaba mucho la brecha A/B en los
dos periodos (~60% en val y ~76% en test), y sobre todo perjudicaba a B. Aun
corregido, la macro FRED **empeora al TFT con significancia** en validación
(+11,2%) y en test (+6,3%), con el daño concentrado en L1–L9. El resultado
principal (H-23) se mantiene. En la disertación se reporta con la magnitud
corregida como sensibilidad (D-31 punto 4).

---

## D-01 · La capa base del Feature Store no contiene features derivados

**Sprint S1 · Decisión de arquitectura**

El plan lista `feature_store.parquet` como entregable de S1, pero el feature
engineering (lags, rolling stats, calendar features del §4.3) es S2. Se
resolvió el solapamiento separando dos capas:

| Capa | Sprint | Contenido |
|------|--------|-----------|
| `feature_store/` (base, *silver*) | S1 | ventas + calendario + precio + macro alineada |
| features derivados | S2 | lags, rolling, calendario codificado, selección macro |

`feature_store_schema()` declara `strict=True`, de modo que si el feature
engineering intentara escribir sus columnas en la capa base la validación
fallaría. Así la capa base permanece reproducible con independencia de cómo
evolucione S2, y S2 puede iterar sin invalidar el artefacto que S1 certificó.

**Excepción deliberada:** `snap` sí se resuelve en la capa base. Colapsar
`snap_CA`/`snap_TX`/`snap_WI` según `state_id` es elegir la columna correcta de
una tabla de dimensiones — relacional, no modelado.

---

## D-02 · La regla anti look-ahead vive en un único módulo

**Sprint S1 · Decisión de arquitectura · Mitiga R07 (riesgo ALTO)**

R07 se adelantó de S2 a S1 porque una fuga de información invalidaría todo el
experimento: el modelo con covariables FRED parecería superar al baseline
simplemente por conocer el futuro, y H₁ se confirmaría por un artefacto
metodológico.

`src/data/align.py` contiene la única implementación de la regla:

```
mes_fuente(t) = mes(t) − FRED_ALIGN_LAG_MONTHS
```

FRED y Census pasan por la misma función, así que no puede ocurrir que una
fuente sea más permisiva que la otra. Cada artefacto lleva una columna de
procedencia (`source_month`) que permite **verificar la ausencia de fuga sobre
el Parquet ya escrito**, sin depender de que el código que lo generó fuera
correcto. `build_feature_store.verify_integrity` revalida la garantía después
del join, por si este la hubiera roto al desalinear fechas.

**Verificación sobre el artefacto real: 0 fugas en 59.181.090 filas.**

---

## D-03 · Limitación conocida del rezago de 1 mes

**Sprint S1 · Limitación a declarar en la metodología**

Un rezago de 1 mes calendario supone que el dato del mes *m* está disponible el
día 1 del mes *m+1*. En la práctica varias series se publican a mitad del mes
siguiente: el CPI de enero aparece hacia el 13 de febrero, la tasa de desempleo
el primer viernes. Para esos ~2 semanas el criterio es **algo optimista**.

El plan de disertación especifica explícitamente el rezago de 1 mes ("la
información del mes t se asigna a partir del primer día del mes t+1"), así que
se implementó como está especificado. `FRED_ALIGN_LAG_MONTHS` es un parámetro
de configuración: endurecer el criterio a 2 meses es cambiar una constante y
reconstruir.

**Acción sugerida:** plantearlo al director. Si se mantiene en 1, debe
declararse esta limitación en el Capítulo 3; si se pasa a 2, hay que
reconstruir ambas capas macro y rehacer el feature store (40 s).

**Confirmado en S2 (decisión #1 de la tabla de decisiones del sprint):** se
mantiene el rezago en 1 mes. La limitación queda declarada en el Cap. 3 según lo
previsto; no se reconstruyeron las capas macro.

---

## D-04 · Catálogo FRED: 20 series, no 50

**Sprint S1 · Decisión del tesista (2026-08-10)**

El texto de S1 en el plan menciona "50 series macro mensuales", pero la Tabla 2
justifica teóricamente solo 8 y la Tabla 1 declara el rango "20-50". Se optó
por **mantener las 20 del catálogo actual** (8 core + 12 extendidas basadas en
FRED-MD).

**Razón:** 50 series arbitrarias aumentarían la colinealidad y encarecerían el
análisis de importancia de RQ3 sin aportar justificación teórica. 20 cumple el
rango declarado y cada una tiene su rationale documentado en `config.py`.

**Nota técnica:** 5 de las 20 (`T10Y2Y`, `VIXCLS`, `DCOILWTICO`, `USEPUINDXD`,
`DTWEXBGS`) son de frecuencia **diaria**, no mensual. `align.to_monthly()` las
promedia por mes, que es el criterio de FRED-MD para series de alta frecuencia
(McCracken & Ng, 2020) y evita que el indicador quede determinado por el ruido
de un único día.

---

## D-05 · Subset de desarrollo FOODS_3 para la contingencia R06

**Sprint S1 · Decisión del tesista (2026-08-10)**

El ETL emite además de los artefactos completos una versión reducida al
departamento `FOODS_3` (823 ítems × 10 tiendas × 1.941 días = 15,9 M filas),
en `m5_long_dev/` y `feature_store_dev/`.

**Razón:** activa desde ya el plan B de R06 (coste de cómputo) y permite iterar
S2–S4 en segundos. `FOODS_3` es el departamento más grande del M5 y el de mayor
peso en el WRMSSE, por lo que es representativo del problema.

**Corrección (S2, ver H-06):** una auditoría previa a S2 encontró que esta
decisión estaba documentada pero no ejecutada — `m5_long_dev/` y
`feature_store_dev/` no existían en disco. Se corrigió corriendo
`make etl-m5-dev && make feature-store-dev`; ambos, más `features_final_dev/`
(la contraparte dev de la capa gold de S2), están confirmados en disco al
cierre de S2.

---

## D-06 · Procesamiento tienda por tienda en vez de streaming global

**Sprint S1 · Decisión de implementación**

Tanto `etl_m5` como `build_feature_store` procesan **una tienda a la vez**
(≈5,9 M filas). El pico de memoria queda acotado con independencia del tamaño
total del dataset, y re-escanear el CSV diez veces cuesta ~1 s por vuelta.

Resultó más simple y más rápido que `sink_parquet` con particionado. El
resultado: 59.181.090 filas transformadas en **10,2 s** y el feature store
completo en **6,4 s**.

---

## D-07 · Particionado `year=YYYY/store_id=XX` con columnas duplicadas

**Sprint S1 · Decisión de implementación**

Las columnas `year` y `store_id` se conservan **dentro** de los archivos además
de en los nombres de directorio, y la lectura usa `hive_partitioning=False`.

**Razón:** así los tipos provienen del Parquet (`year → Int16`) y no de la
inferencia sobre nombres de directorio, que daría `Int64` y rompería el
contrato. La selección por rango sigue siendo eficiente porque
`load_m5_long()` / `load_feature_store()` construyen la lista de rutas por glob
antes de abrir ningún archivo.

---

## D-08 · La cobertura de tests no se cumple excluyendo módulos

**Sprint S1 · Corrección de proceso**

`pyproject.toml` excluía `download_m5.py` y `etl_fred.py` del cómputo de
cobertura "porque requieren el dataset real y llamadas a la API". Con esas
exclusiones el proyecto reportaba **84%**; midiendo sin ellas la cobertura real
era **56%**.

**Qué se hizo:** ambos módulos se testean con archivos sintéticos y mocks, y
las exclusiones se eliminaron. La cobertura actual es **83% honesta**, sin
módulos ocultos. Queda una nota en `pyproject.toml` para no repetirlo.

---

## D-09 · Una sola fuente de verdad para la configuración de linting

**Sprint S1 · Corrección de proceso**

`.pre-commit-config.yaml` pasaba su propio `--extend-ignore` al hook de flake8,
que **pisaba** al archivo `.flake8`. El resultado: `flake8 src tests` y el hook
daban veredictos distintos sobre el mismo código, y los commits rebotaban por
errores que la verificación local no detectaba.

**Qué se hizo:** se eliminó el bloque `args` del hook; `.flake8` es ahora la
única fuente. En paralelo, el tesista pineó exactamente `black==24.4.2`,
`isort==5.13.2` y `flake8==7.1.0` en `environment.yml` para que coincidan con
los `rev` de pre-commit, y fijó el resto del stack con `==`.

**Regla operativa:** al actualizar los `rev` de `.pre-commit-config.yaml` hay
que actualizar los tres pines de `environment.yml` a la vez. No hay
sincronización automática.

**Actualización 2026-09-26:** se retiraron los pre-commit hooks del repo
(`.pre-commit-config.yaml`, `.secrets.baseline`, `make install-hooks` y las
dependencias `pre-commit`, `nbstripout` y `detect-secrets`) para simplificar
el flujo de commit. `.flake8` sigue siendo la única fuente de configuración
de linting; la verificación es ahora manual: `make lint` (flake8) y
`make format` (black + isort). Los notebooks ya no se limpian de outputs al
commitear: si se quieren commitear sin outputs, limpiarlos desde Jupyter
("Clear All Outputs") antes del `git add`.

---

## D-10 · `expect_full` separa qué construir de qué exigir

**Sprint S1 · Decisión de API**

`run_etl` y `build_feature_store` deducían "¿debe cumplirse el conteo exacto
del M5?" de "¿se pidió algún subset?". Son afirmaciones distintas: sobre una
fuente reducida, construir todo lo que hay es cierto y exigir el M5 completo no.

`expect_full` es ahora un parámetro explícito, con esa deducción como valor por
defecto. El invariante duro (30.490 × 1.941 = 59.181.090) se mantiene para el
pipeline real, porque entrenar sobre un subset creyéndolo completo invalidaría
la comparabilidad con la literatura del M5.

---

## D-11 · `features_final/` particionado en vez de un `features_final.parquet` único

**Sprint S2 · Decisión de arquitectura**

El plan maestro lista `features_final.parquet` (un solo archivo) como
entregable. Con 59.181.090 filas × ~132 columnas eso pesaría del orden de
2,5 GB, y un único Parquet fuerza a materializarlo entero en RAM tanto para
escribirlo como para leerlo — el mismo problema que S1 ya había resuelto para
`feature_store/`.

**Qué se hizo:** se mantiene el mismo particionado `year=YYYY/store_id=XX/` de
S1, ahora bajo `FEATURES_FINAL_DIR` (`data/processed/features_final/`), con su
contraparte `FEATURES_FINAL_DEV_DIR`. Permite escribir y leer por partición sin
cambiar de estrategia de I/O respecto del resto del pipeline.

**Verificado sobre el artefacto real:** 59.181.090 filas × 132 columnas, 60
archivos Parquet, ~2,0 GB en disco (dentro del rango estimado de 2–3 GB).

---

## D-12 · Familias H1/H28: separar causalidad de disponibilidad a horizonte

**Sprint S2 · Decisión de diseño — núcleo metodológico de S2**

El diseño original trataba `y(t-1)` como un feature más. Es correcto que sea
**causal** (`f(t)` no contiene `y(t)`), pero no es **utilizable en un
pronóstico directo a horizonte h=28**: al predecir el día T+15, `y(T+14)`
todavía no se ha observado en el origen T. Son dos propiedades distintas que el
plan confundía: la causalidad es propiedad de la tabla (se impone con
`offset ≥ 1` en `causal_expr`); la disponibilidad a horizonte h es propiedad del
esquema de pronóstico y no se puede codificar en una columna sin fijar un
origen T.

**Qué se hizo:** el registro (`src/features/registry.py`) etiqueta cada
`FeatureSpec` de `sales` con una de dos familias:

- **H1** (`offset=1`): válida solo para un modelo autoregresivo de un paso.
- **H28** (`offset=FEATURE_HORIZON_SAFE_OFFSET=28`): la única utilizable por un
  modelo de pronóstico directo a h=28 en cualquiera de sus 28 pasos.

`assert_horizon_safe(specs, horizon)` en `src/features/temporal.py` lanza si se
intenta usar una feature de familia H1 donde se exige seguridad a horizonte
h=28. Importa en la práctica: `sales_lag_1` en `time_varying_known_reals` de un
TFT sería fuga catastrófica (el decoder recibiría el ground truth de un día
futuro), y en LightGBM directo a h=28 inflaría el [GATE] de S3 dejándolo sin
significado.

---

## D-13 · `is_active`: resolver el 20,78% de `sell_price` nulo sin imputar

**Sprint S2 · Decisión de diseño**

El 20,78% de `sell_price` nulo no son datos faltantes: son filas anteriores a
que el ítem se introdujera en esa tienda. `pytorch-forecasting` no acepta NaN en
variables reales, y rellenar hacia atrás sería look-ahead (el modelo vería un
precio que en ese momento no existía).

**Qué se hizo:** `flag_exprs()` (`src/features/flags.py`) emite la bandera
`is_active = (d ≥ min(d con sell_price no nulo))`, calculada `.over(SERIES_KEYS)`.
S3/S4 entrenan exclusivamente sobre `is_active == 1`; la bandera nunca se pasa
como input del modelo. **Nota obligatoria del propio catálogo:** el mínimo se
toma sobre toda la serie, lo que técnicamente es información futura vista desde
una fila temprana — pero como se usa solo para *excluir filas de entrenamiento*
y nunca como *input* del modelo, no sesga el pronóstico. Se declara
`family="mask"` (no H1/H28) y queda exenta de `assert_horizon_safe`.

---

## D-14 · Ventana canónica única `d ≥ 366` para todos los modelos

**Sprint S2 · Decisión de diseño**

`sales_lag_365` deja nulos los primeros 365 días de cada serie (≈25,5% del
train). El artefacto **conserva esos nulos** — no se imputan ni se recortan
filas al escribir `features_final/` — pero dejar que cada modelo decida cuántas
filas tolera (LightGBM acepta nulos, el TFT no) confundiría, en la tabla
comparativa del Cap. 4, el efecto del modelo con el efecto del tamaño del
training set.

**Qué se hizo:** se fija `MODEL_TRAIN_START = "2012-01-29"` (`d_366` =
`M5_DAY_ONE + FEATURE_WARMUP_DAYS`) como origen de entrenamiento único para
**todos** los modelos de la comparativa, con independencia de si ese modelo en
particular tolera nulos. `has_full_history` (bandera de régimen) hace ejecutable
el criterio sin que S3/S4 tengan que reimplementarlo.

---

## D-15 · Rezago macro de modelado de 2 meses

**Sprint S3 · Decisión de diseño — implementa H-09**

Alternativa considerada y descartada: congelar la macro en el valor del
origen (más informativa, pero obliga a ensamblar una tabla por origen o a
añadir `h` como feature, con duplicación ×28 de las filas de entrenamiento).
Se eligió el rezago de 2 meses por ser demostrablemente seguro, mantener la
tabla única y espejar el mecanismo ya existente de `FRED_ALIGN_LAG_MONTHS`.

**Coste:** se pierde ~1 mes de información en los días tempranos del
horizonte.

---

## D-16 · `MODEL_TRAIN_START_EFFECTIVE = "2012-02-01"`

**Sprint S3 · Decisión de diseño**

D-14 fijó `MODEL_TRAIN_START = 2012-01-29` (`d_366`) mirando SOLO el
warm-up de `sales_lag_365`. Con H-09 aparece un segundo warm-up: el frame
macro mensual arranca en 2010-12, `_yoy` necesita 12 meses (primer valor no
nulo en **2011-12**), y con el rezago de modelado de 2 meses la primera
fecha servible es **2012-02-01**. La constante es el **máximo de ambos
warm-ups**.

Se aplica a A, B y C por igual —aunque A no use macro— porque ese es el
invariante que D-14 protege: si A arrancara 3 días antes, la tabla del
Cap. 4 confundiría el efecto del modelo con el del tamaño del training set.

**Coste medido:** 3 días de 1.068 (0,28% del train). Arreglarlo de raíz
exigiría re-descargar FRED desde 2009-12 y reconstruir, lo que cambiaría
`n_valid` en la selección macro y podría alterar `config_c_columns`,
invalidando `results/macro_feature_selection.json` (commiteado) por 3 días
de datos. Test derivacional que prueba que 2012-02-01 es el **mínimo** que
funciona, no un valor con margen.

---

## D-17 · `is_active` filtra solo en entrenamiento, nunca en evaluación

**Sprint S3 · Decisión de diseño**

D-13 la define como criterio para excluir filas de entrenamiento. Aplicarla
también a validación/test es un error distinto y más grave: el WRMSSE
pondera y escala sobre TODAS las series-día del horizonte (definición
oficial del M5), así que descartar filas al predecir haría que cada modelo
se evaluara sobre un conjunto ligeramente distinto y las cifras del Cap. 4
dejarían de ser comparables.

Medido en el subset dev: filtrar en validación perdía **13.704 filas de
2.993.172**, en silencio y de forma desigual entre series. Se detectó
porque `verify_forecasts` (`src/models/baseline_lgbm.py`) exige el conteo
exacto por ventana; sin esa verificación habría llegado al Cap. 4.

---

## D-18 · statsforecast en vez de statsmodels para los baselines estadísticos

**Sprint S3 · Decisión de implementación**

El plan (§S3, objetivos 1-2) especifica statsmodels "sobre subconjunto
representativo". Pero el entregable exige WRMSSE en los 12 niveles para
todos los baselines, y eso requiere pronósticos bottom-level para las
30.490 series. `statsforecast 2.1.1` (ya pinneado) paraleliza sobre los 16
cores y lo hace viable.

**Catálogo:** `Naive`, `SeasonalNaive(7)`, `AutoETS`, `AutoARIMA`, más
`CrostonClassic`, `TSB` y `ADIDA` — estos tres son benchmarks oficiales del
M5 para demanda intermitente, pertinentes porque el 78,2% de las series
tiene >50% de días en cero. Se declara la sustitución de motor en el Cap. 3.

**Actualización 2026-09-26:** el catálogo de 7 modelos se redujo a 2
(`SeasonalNaive` + LightGBM) por presupuesto de cómputo — ver D-23. La
elección de `statsforecast` como motor sigue vigente y esta decisión no se
revierte: hoy respalda un único modelo estadístico (`SeasonalNaive`) en vez
de los cuatro originales (`Naive`, `SeasonalNaive`, `AutoETS`, `AutoARIMA`).
`CrostonClassic`, `TSB` y `ADIDA` — los benchmarks de demanda intermitente —
quedan fuera de alcance; la limitación que eso implica para el 78,2% de
series intermitentes se declara en D-23.

---

## D-19 · Hiperparámetros fijos e idénticos en A/B/C

**Sprint S3 · Decisión de diseño**

El plan (§1.2, §5.2) exige "mantener constante la arquitectura base" para
aislar el efecto de las covariables. Tunear por configuración introduciría
el presupuesto de HPO como segundo factor y debilitaría la interpretación
causal del [GATE]. Optuna queda para S4, como prevé el plan.
`assert_hyperparameters_are_config_invariant`
(`src/models/baseline_lgbm.py`) hace el criterio ejecutable.

---

## D-20 · Definición operativa del WRMSSE

**Sprint S3 · Decisión de diseño**

La escala se calcula desde la primera venta no nula (ver H-11) sobre el
periodo de entrenamiento; los pesos son los dólares de los últimos 28 días
del periodo de entrenamiento, normalizados a 1 dentro de cada nivel; los 12
niveles contribuyen 1/12 cada uno.

Se persisten **dos scopes** en `results/wrmsse_weights.parquet` —
`"validation"` (escala y pesos hasta 2014-12-31) y `"test"` (hasta
2015-12-31) — para que S4/S5 evalúen con exactamente los mismos pesos y no
los re-deriven.

Series con escala nula, cero o NaN: peso 0, excluidas, contadas y
reportadas; el resto del nivel se renormaliza para que Σw siga siendo
exactamente 1. Sobre el artefacto completo: 29.527 series con escala > 0 en
el nivel 12; 963 excluidas (949 sin ninguna venta en train + 12 con menos
de 2 observaciones tras el recorte + 2 con escala 0).

---

## D-21 · S3 no toca el test set

**Sprint S3 · Decisión de sprint**

Todo lo que S3 reporta se calcula sobre validación 2015 con orígenes
rodantes. El test 2016 queda sellado hasta la evaluación final conjunta con
los modelos DL. Usar `test_windows()` exige un flag explícito
(`--split test` en `baseline_stats.py`, `allow_test=True` en
`baseline_lgbm.py`) y emite `WARNING`; `run_baselines.py` (el orquestador
del [GATE] de S3) ni siquiera expone ese flag.

---

## D-22 · Retiro del US Census Bureau (MARTS) del alcance del proyecto

**Sprint S1-S3 (decisión tomada 2026-09-26) · Decisión de alcance — resultado
negativo documentado**

**Contexto:** Census se integró en S1 (H-02) como fuente independiente de
FRED para el vector macro. En S2 se corrigió un bug real que le impedía
responder (H-05: `time` en el parámetro `get`) y se alinearon 3 categorías a
la jerarquía del M5 (`4451` Grocery, `452` General Merchandise, `722` Food
Services), tras descartar `44000` por ser idéntica a `fred_RSXFS`
(correlación 1,0). En S3 se corrigió además un bug de nombrado que había
dejado a esas 3 columnas fuera de la Config. B en silencio (H-10). Pese a
todo ese trabajo correctivo, en el proceso de selección macro MI/CCF de S2
(n=48 meses) **las tres series Census terminaron `excluded_not_significant`**
en `results/macro_feature_selection.json` — no superaron el test de
significancia por permutación, y no aportaron señal única sobre las 20
series `fred_*` (H-08).

**Decisión:** retirar Census por completo del alcance del proyecto, no
dejarlo como código muerto. Se eliminaron `src/data/etl_census.py`,
`tests/test_etl_census.py`, el target `make etl-census`, las constantes
`CENSUS_API_KEY`/`CENSUS_*` de `src/config.py` y `.env.example`,
`data/raw/census/` y `census_retail_daily.parquet`.

**Alternativas consideradas:**

1. Dejarlo como código muerto, sin invocarlo en ningún pipeline —
   descartada: mantiene una API externa, una clave y un módulo enteros sin
   ningún beneficio, y confunde a quien lea el repo sobre qué está
   efectivamente en producción.
2. Mantenerlo en el feature store pero garantizar que nunca se seleccione —
   descartada: añade 3 columnas, complejidad de nombrado (el mismo infijo
   `marts_` que motivó H-10) y superficie de bugs futuros a cambio de cero
   beneficio, dado que el resultado de la selección MI/CCF ya es concluyente.

**Consecuencias:**

- `feature_store/` pasa de 42 a **39 columnas** (19 id/calendario + 20
  `fred_*`; ya no hay `census_*`), sobre las mismas **59.181.090 filas**.
- `features_final/` pasa de 132 a **123 columnas** (39 base + 29 sales + 12
  calendario + 3 flags + 40 macro-derivadas `_z`/`_yoy`), mismas filas.
- Tamaños de configuración: A=36, B=76 (antes 82), C=40. Config. C **no se ve
  afectada**: sigue con el mismo deficit de 2 de 10 covariables esperadas
  (`fred_TOTALSL`, `fred_UNRATE` — ver H-08), porque ninguna columna Census
  había entrado nunca a Config. C.
- Tests: 531 passed, 81,58% de cobertura (se eliminó `test_etl_census.py`
  junto con el módulo).
- Re-run dev (subset `FOODS_3`, validación, 13 orígenes,
  `results/baseline_results_dev.csv`, gate CUMPLE): WRMSSE de LightGBM
  B/tweedie pasa de 0,266499 (con Census) a **0,267350** (sin Census) — una
  diferencia de ~0,0009, prácticamente nula, consistente con que Census no
  aportaba señal.
- Resultado negativo documentado para el Cap. 3 (metodología: fuente
  descartada tras validación empírica, no por conveniencia) y para la
  discusión de RQ3 en el Cap. 4 (una fuente macro adicional integrada
  correctamente puede, aun así, no aportar información incremental sobre un
  panel FRED ya razonablemente amplio).

---

## D-23 · Reducción de alcance de modelos: baselines S3 (SeasonalNaive + LightGBM) y TFT A vs. B en S4

**Sprint S3-S4 (decisión tomada 2026-09-26) · Decisión de alcance — presupuesto
de cómputo**

**Contexto:** D-18 fijó un catálogo de 7 modelos estadísticos
(`Naive`, `SeasonalNaive`, `AutoETS`, `AutoARIMA`, `CrostonClassic`, `TSB`,
`ADIDA`) sobre `statsforecast`. El presupuesto medido sobre el M5 completo ×
13 ventanas fue **≈18,8 h**, de las cuales `AutoARIMA` y `AutoETS` por sí
solos (con `Naive`) consumían **12,61 h** — más de dos tercios del
presupuesto por dos modelos que no son el foco de H₁. En paralelo, el diseño
original de S4 contemplaba TFT, DeepAR y N-HiTS, lo que multiplica por tres
el costo de entrenamiento/tuning de deep learning sin multiplicar por tres la
evidencia relevante para H₁ (que compara solo dos configuraciones de
covariables dentro de una misma arquitectura).

**Decisión:**

- **S3:** el catálogo de baselines se reduce a **2 modelos**:
  `SeasonalNaive` (estadístico) y LightGBM. `RUN_MATRIX` pasa a **6 runs**
  (`SeasonalNaive` + LightGBM {A,B,C}×tweedie + {A,B}×regression), en vez de
  12 runs / 7 modelos. Config. C se mantiene **solo para LightGBM** (sigue
  siendo la evidencia de RQ3).
- **S4 (aún no implementado):** el modelo de deep learning se reduce a
  **TFT únicamente**, comparando **Config. A vs. Config. B**. Se elimina
  DeepAR y N-HiTS del alcance. H₁ no cambia en su formulación
  (WRMSSE(TFT_B) < WRMSSE(TFT_A), bootstrap pareado B=1000, p<0,05), solo en
  qué modelo la evalúa. Queda pendiente decidir la librería de TFT
  (`pytorch-forecasting` vs. la implementación de TFT de `neuralforecast`,
  ambas ya pinneadas en `environment.yml`).

**Alternativas consideradas:**

1. Mantener los 7 modelos estadísticos y recortar solo el número de
   orígenes de validación (13→4, ya contemplado como palanca en la matriz de
   riesgos, R06) — descartada como única medida: divide el costo ×3,25 pero
   no resuelve que `CrostonClassic`/`TSB`/`ADIDA` y `AutoETS`/`AutoARIMA`
   añaden alcance de evaluación (demanda intermitente, comparación de
   motores estadísticos) que no es el objeto de ninguna pregunta de
   investigación de esta disertación.
2. Mantener DeepAR y N-HiTS en S4 y recortar el HPO en su lugar —
   descartada: seguiría exigiendo tres pipelines de entrenamiento/tuning
   completos por Config. A/B, cuando H₁ solo necesita uno (TFT) para
   responder la pregunta formulada.

**Consecuencias:**

- Presupuesto de cómputo estadístico: **≈0,65 h** (`SeasonalNaive` solo)
  sobre el M5 completo × 13 ventanas, en vez de ≈18,8 h. LightGBM añade
  ~5-10 min por run (6 runs). D-18 (elección de `statsforecast`) **sigue
  vigente**, ahora respaldando un solo modelo estadístico en vez de cuatro.
- **Limitación a declarar explícitamente en el Cap. 3/4:** el 78,2% de las
  series del M5 son de demanda intermitente (>50% de días en cero). Al
  retirar `CrostonClassic`, `TSB` y `ADIDA` — los benchmarks oficiales del M5
  para ese régimen — la cobertura de series intermitentes queda solo en
  manos de `SeasonalNaive` y de LightGBM con objetivo `tweedie` (que
  maneja razonablemente la inflación de ceros, pero no es un modelo
  especializado en demanda intermitente).
- S4 compara únicamente TFT_A vs. TFT_B; no hay comparación entre
  arquitecturas de deep learning en esta disertación. Debe declararse como
  alcance acotado, no como omisión no discutida.
- Ver también la actualización 2026-09-26 en D-18 y la fila R06 de la matriz
  de riesgos, cuyas cifras de presupuesto (18,8 h / 7 modelos) corresponden
  al alcance anterior a esta decisión.
- Presupuesto realmente medido en el run completo del 2026-10-03: ver H-17.

---

## D-24 · Tratamiento del [GATE] NO CUMPLE de S3

**Sprint S3-S4 (propuesta 2026-10-03) · Decisión de diseño — Propuesta —
pendiente de validación del director**

**Contexto:** el run completo de S3 arrojó [GATE] NO CUMPLE (H-16): con
tweedie, B es +1,60% peor que A y C +2,42% peor; con regression, B mejora a A
en −1,05%. En dev el gate cumplía. Hay que decidir qué hacer antes de abrir S4.

**Decisión propuesta:**

- El resultado **no bloquea S4**. Es la materialización de R04 (resultado
  nulo/negativo), que el plan trata como publicable, y el propio orquestador
  lo registra como *null finding*, no como error.
- **No se redefine la Config. B a posteriori** mirando los resultados de
  validación. B sigue siendo el vector macro completo (76 columnas) y el
  brazo principal de H₁ para TFT_B.
- Cualquier cambio de covariables para el TFT (p. ej. usar solo las `_yoy`, o
  eliminar los `_z` de series con tendencia, según la hipótesis de H-16) se
  **declara antes de ver resultados del TFT**, se justifica por H-16 y se
  reporta como **análisis secundario**, manteniendo la Config. B original
  como brazo principal de H₁.
- La significancia del gate de S3 se cierra con el bootstrap de D-25 sobre
  LightGBM A vs. B.

**Alternativas consideradas:**

1. Bloquear S4 hasta "arreglar" la Config. B — descartada: es p-hacking
   sobre el conjunto de validación (la misma razón por la que existe el
   plan de R04) y consume tiempo de un cronograma ya desfasado (§7 del
   informe al director).
2. Cambiar la Config. B silenciosamente (p. ej. quitar los `_z`) y reportar
   solo el resultado favorable — descartada: invalida la interpretación de
   H₁ y contradice D-19 (aislar el efecto de las covariables).

**Consecuencias:** el Cap. 4 reporta el contraste dev/full y el patrón por
nivel como hallazgo; si el análisis secundario con `_yoy` solamente mejora,
se presenta como exploratorio (generado a partir de H-16), no como
confirmatorio.

---

## D-25 · Diseño del bootstrap pareado para los contrastes de H₁

**Sprint S3-S4 (propuesta 2026-10-03) · Decisión de diseño — Propuesta —
pendiente de validación del director**

**Contexto:** el gate de S3 y H₁ (plan §5.3) exigen un bootstrap pareado,
B=1.000, p<0,05. No existe aún módulo de bootstrap en `src/evaluation/`
(solo `hierarchy`, `metrics`, `tracking`). Conviene fijar el diseño antes de
implementarlo.

**Decisión propuesta:**

- **Remuestreo estratificado** con reemplazo de series **dentro de cada uno
  de los 12 niveles**, sobre las contribuciones `w_i · RMSSE_i`; los
  **mismos índices** remuestreados para ambos modelos (pareado).
- B=1.000 réplicas, semilla fija. Estadístico: diferencia de WRMSSE
  (modelo B − modelo A). IC 95% por percentiles; p-valor unilateral
  (H₁: B<A); d de Cohen sobre las diferencias por serie (plan §5.3).
- Módulo nuevo `src/evaluation/bootstrap.py`, con tests.
- **Orden de aplicación:** primero a LightGBM A vs. B en validación (cierra
  el gate de S3 con significancia estadística, requiere H-18 resuelto);
  después a TFT_A vs. TFT_B en test 2016 (contraste de H₁).

**Alternativa considerada:** remuestrear solo las series del nivel 12 y
re-agregar la jerarquía en cada réplica — más fiel a la estructura (los
niveles agregados dependen de las mismas hojas), pero mucho más costosa
(re-agregar 42.840 series ×1.000 réplicas). Se deja como **análisis de
sensibilidad**, no como diseño principal.

**Consecuencias:** el remuestreo estratificado sobre contribuciones trata las
series de distintos niveles como independientes, aproximación que debe
declararse en el Cap. 3 (los niveles agregados no son independientes de las
hojas); el análisis de sensibilidad acota su efecto.

**Resultado (2026-10-03, `results/bootstrap_lgbm_val.json`, `make
bootstrap-lgbm`):** validación 2015, B=1.000, semilla 42, sobre los
pronósticos del run completo traídos del servidor (entonces en `forecasts_full/`, hoy `data/processed/forecasts/`, H-18 resuelto).
Δ = WRMSSE(tratamiento) − WRMSSE(A); p unilateral para H₁ (tratamiento < A).

| Comparación | WRMSSE A | WRMSSE trat. | Δ | Δ% | IC 95% | p (1c) | d_z (L12) |
|---|---:|---:|---:|---:|---|---:|---:|
| A vs B (tweedie)\* | 0,65395 | 0,66571 | +0,01176 | +1,80% | [−0,00280; +0,02536] | 0,950 | −0,062 |
| A vs C (tweedie) | 0,65395 | 0,66980 | +0,01585 | +2,42% | [+0,00094; +0,03024] | 0,979 | −0,023 |
| A vs B (regression) | 0,68806 | 0,68085 | −0,00721 | −1,05% | [−0,01811; +0,00355] | 0,102 | −0,030 |

\* B/tweedie es el run reentrenado por `shap-analysis` (0,665709), no el del
CSV (0,664427) — ver H-19.

Lectura: **ninguna comparación muestra una mejora significativa de la macro**
(H₀ no se rechaza en ningún par). B/tweedie no es significativamente
distinto de A (el IC contiene 0); C/tweedie es significativamente **peor** que
A (IC enteramente positivo); con `regression`, B mejora −1,05% pero sin
significancia (p=0,10). Los d_z son triviales (|d_z| < 0,1) y de signo
negativo: a nivel SKU (L12, sin ponderar) la macro mejora marginalmente, y la
pérdida se concentra en los niveles agregados (Σd_i por nivel, B/tweedie:
L1 +0,0349, L2 +0,0246 … L10 −0,0015, L11 −0,0011, L12 −0,0010).
**Limitación confirmada:** L1 tiene una sola serie y L2/L4 tres, así que su
contribución a Δ es prácticamente constante entre réplicas: el IC refleja la
incertidumbre de los niveles con muchas series, no la de los agregados, donde
se concentra la diferencia. El bootstrap por ventanas temporales queda fuera
por decisión de alcance (2026-10-03); declararlo en el Cap. 3.

---

## D-26 · Arranque de S4 (TFT): librería, HPO y protocolo

**Sprint S4 (propuesta 2026-10-03) · Decisión de diseño — Propuesta —
pendiente de validación del director**

**Contexto:** D-23 dejó pendiente la librería de TFT. `environment.yml` ya
pinnea `torch 2.13.0`, `neuralforecast 3.2.1`, `pytorch-forecasting 1.8.0`,
`pytorch-lightning 2.5.6` y `optuna 4.9.0`. `run_pipeline.sh` aún no tiene
etapa de DL.

**Decisión propuesta:**

- **Librería: `neuralforecast`.** Razones: covariables `futr_exog`,
  `hist_exog` y `stat_exog` nativas; muestreo por ventanas; y ecosistema
  Nixtla compartido con `statsforecast` (ya en uso, D-18) y
  `hierarchicalforecast` (S5). `pytorch-forecasting` con `TimeSeriesDataSet`
  es más pesado en memoria con 30.490 series largas (riesgo R05/R06).
- **Hiperparámetros idénticos para A y B** (lógica de D-19): Optuna sobre el
  subset `FOODS_3` tuneando **solo la Config. A** y **congelando** esos
  valores para B. Es conservador respecto de H₁: si hubiera sesgo, favorece
  a A, no a B.
- **Protocolo:** early stopping/HPO sobre validación 2015 (con el holdout
  separado que propone H-15); ajuste final sobre train+validación y
  **evaluación única en test 2016** con `scope="test"` (pesos de D-20), sin
  tocar el test antes (D-21).
- **≥3 semillas por configuración**, reportando media y dispersión.
- **Macro como `futr_exog`**, con el rezago de modelado de 2 meses (D-15), de
  modo que esté disponible en todo el horizonte sin fuga.
- **GPU obligatoria para el run full**: confirmar disponibilidad en el
  servidor antes de empezar (R03).

**Alternativas consideradas:** `pytorch-forecasting` (descartada por
memoria, ver arriba); tunear A y B por separado (descartada: introduce el
presupuesto de HPO como segundo factor, igual que D-19).

**Nota (2026-10-04):** GPU confirmada en el servidor (NVIDIA H200, 141 GB
HBM3e; R03 mitigado). Propuesta adicional, pendiente de validación: el
pronóstico principal de cada configuración es la **media de las 3 semillas**
(reduce la varianza de semilla, que H-19 midió en ~0,0013 en LightGBM —diferencia entre dos corridas, no una desviación estándar; ver H-24—),
reportando además la dispersión por semilla.

**Consecuencias:** se necesita una etapa `tft` en `run_pipeline.sh` y su
empaquetado (`models/*.ckpt`, pronósticos); memoria y tiempo de S4 se miden
aparte (H-17). Cualquier variante de covariables derivada de H-16 sigue las
reglas de D-24.

---

## D-27 · Ajustes de coste del TFT tras el benchmark (H-20)

**Sprint S4 (2026-10-05) · Decisión de ingeniería**

- **Inferencia:** `valid_batch_size=512` e `inference_windows_batch_size=4096`
  en `TFT_PARAMS`. No cambian el modelo ni el `val_loss` (H-20).
- **TF32** (`torch.set_float32_matmul_precision("high")`) en todos los runs:
  se aplica por igual a A, B y todas las semillas, así que no sesga H₁.
- **`val_check_steps` 100 → 200 y `early_stop_patience_steps` 5 → 3:**
  validaciones máximas 30 → 15 y tolerancia antes de parar 500 → 600 pasos.
  Peor caso por run de Config. B (3.000 pasos): ~47 → ~31 min; 6 runs finales
  ~3,1 h en serie. *(Cifras con los defaults 64/112; superadas por los
  ganadores del HPO, 128/168: ~81 min por run de B — ver H-21.)*
- **`windows_batch_size` queda fijo en 1.024** (corregido el 2026-10-05).
  La idea inicial era incluirlo en Optuna, porque cambia la dinámica de
  aprendizaje. Pero el chequeo de la esquina más cara del espacio sobre la
  Config. B en el M5 completo (`hidden_size=128`, `input_size=168`,
  `windows_batch_size=4096`, `--fit-only`) dio **CUDA OOM con 121 GB en uso**.
  La memoria escala ~ `windows_batch_size` × `hidden_size` × (`input_size` +
  28): 4.096 o 2.048 con 128/168 no caben (~300 / ~160 GB estimados). Como
  los ganadores de A se congelan para B (D-26), el espacio debe ser viable en
  B, así que se priorizó la capacidad del modelo y se fijó el batch. Peor caso
  restante (1.024/128/168) **medido en B: 82,9 GB de GPU, 0,92 s/paso y
  ~139 s por validación** (peor caso de un run final de B: ~81 min).
- **Sanity check de Lightning desactivado** (`num_sanity_val_steps=0`):
  `neuralforecast` 3.2.1 no lo desactiva, y sus 2 lotes de validación entraban
  en `valid_trajectories` como `(paso 0, val_loss parcial)`. En el chequeo de
  la esquina aparecía como "mejor val_loss@paso 0", y habría contaminado el
  objetivo de Optuna (mínimo de esa lista). `_training_summary` descarta
  además cualquier entrada del paso 0. Las cifras de H-20 no cambian (el
  mejor val_loss era el del paso 300).
- **Paralelismo:** Optuna (Fase 4) con 4 workers, uno por GPU, sobre un
  almacenamiento compartido, y los runs finales repartidos entre las 4 GPUs.
- **HPO de la Fase 4 (`src/models/tune_tft.py`):** 32 trials de
  `TFT_TUNE_MAX_STEPS = 1.500` pasos (hasta 7 validaciones con
  `val_check_steps=200`, paciencia 3 activa) en FOODS_3 y Config. A, con 4
  hiperparámetros (`hidden_size`, `learning_rate`, `dropout`, `input_size`): basta
  para ordenar configuraciones, no para converger, y 32 × ≤1.500 pasos repartidos
  en 4 GPU cabe en el presupuesto. `MedianPruner(n_startup_trials=5,
  n_warmup_steps=400)` sobre el `global_step`; TPE con semilla `42 + worker` y
  `constant_liar`. Almacenamiento: `JournalStorage` de archivo, no SQLite,
  porque escriben 4 procesos a la vez (SQLite se bloquea en FS compartidos).
  El objetivo es el mínimo `val_loss` del holdout de 56 días (escala original
  de ventas, comparable entre trials); las ventanas de 2015 no se tocan.

**Alternativas descartadas:** `val_check_steps=300` con paciencia 2 (~26 min
por run, pero el early stopping podría parar hasta 300 pasos lejos del
óptimo); reducir el holdout a 28 días (una sola ventana por serie: validación
29 veces más barata, pero con un `val_loss` concentrado en diciembre y mucho
más ruidoso).

---

## D-28 · Implementación de la Fase 5 de S4 (runs finales, gate y test único)

**Sprint S4 (2026-10-05) · Decisión de ingeniería — aprobada por el usuario**

- **Etapas.** `make tft` / `bash scripts/server/run_pipeline.sh tft` ejecuta
  `run_tft.sh val`: cola B s1–s3 y luego A s1–s3, 1 proceso por GPU
  (`CUDA_VISIBLE_DEVICES`), ensamble `--ensemble` por configuración,
  check-only y `run_dl gate`. `make tft-test` / `run_pipeline.sh tft-test`
  ejecuta `run_tft.sh test`. La etapa `all` incluye `tft`, pero **no**
  `tft-test`: el test nunca se lanza solo.
- **Paralelismo limitado por la RAM del contenedor (128 GB exactos), no por
  las GPU.** val: 3 procesos (~37,5 GB c/u, H-20). test: 2 procesos (el panel
  de train hasta 2015 es ~33% mayor, ~50 GB estimados por proceso; 3
  procesos, ~150 GB, no caben). Con 4 procesos simultáneos val también
  haría OOM del contenedor. Ajustable con `MAX_PARALLEL` tras ver el
  `pico RAM` real en `logs/tft_val_*.log`. Coste de pared: val 2 tandas ≈
  ≤3 h; test 3 tandas ≈ ≤4,2 h (cota con el peor caso de B, H-21).
- **[GATE CRÍTICO].** `run_dl gate` escribe `results/dl_results.csv` (WRMSSE
  total y L1–L12, por semilla y por ensamble), `results/tft_gate_val.json` y
  `results/bootstrap_tft_val.json`. Criterio estricto: WRMSSE(ens. B) <
  WRMSSE(ens. A). Sale con código 0 aunque NO CUMPLA; si NO CUMPLE se trata
  como en D-24 (*null finding*, se sigue a test sin cambiar covariables),
  pendiente de validación del director. El test no se lanza solo.
- **Test único (D-21).** TFT reajustado con train hasta 2015-12-31 y early
  stopping en los últimos 56 días de 2015 (mismo protocolo desplazado), 5
  `test_windows()`, `scope="test"` y flag `--allow-test` obligatorio.
  LightGBM A/B × {tweedie, regression} se reentrena hasta 2015-12-31 **sin**
  early stopping, con `num_boost_round` = árboles del booster de validación
  guardado (A tweedie 136, A regression 331, B tweedie 133, B regression
  312); no se reescala por el año extra (limitación a declarar).
  SeasonalNaive se evalúa en test (config "n/a"). Salidas:
  `forecasts/*_test.parquet`, `results/baseline_results_test.csv`,
  `results/test_results.csv` y `results/bootstrap_tft_test.json` (H₁).
- **Centinela de test.** `run_dl test-report` y `run_tft.sh test` se niegan
  a correr si existe `results/test_results.csv` sin `--force` / `FORCE=1`. El
  CSV se escribe al final, para no marcar el test como consumido si algo
  falla antes.
- **`src/evaluation/bootstrap.py`:** nuevos `--files` y `--no-baseline-check`
  (rutas arbitrarias para el contraste TFT_A vs TFT_B); retrocompatible con
  `make bootstrap-lgbm`.
- **Riesgos y pendientes.** (i) El smoke real del TFT en test no se ejecutó
  en local (CPU demasiado lenta): antes de la cola en el servidor correr
  `python -m src.models.tft --config B --seed 1 --split test --allow-test
  --max-steps 5` y borrar sus artefactos (o usar `--force` después).
  (ii) `baseline_lgbm.load_refit_frame` duplica parte de
  `dataset.load_modeling_frame`: mantener sincronizados. (iii) El IC del
  bootstrap es optimista por la dependencia jerárquica (D-25).

---

## D-29 · Política de notebooks de documentación

**Sprint S4 (2026-10-10; revisada el 2026-10-10) · Decisión de ingeniería**

**Revisión (2026-10-10): los notebooks 04, 05 y 06 pasan de "leen
artefactos y llaman a `src/`" a "autocontenidos sobre el subset dev
`FOODS_3`".** Motivo: poder seguir y entender el proceso completo celda a
celda, con una corrida corta y poco frágil en el servidor que no dependa de
`features_final/`, `mlruns/` ni de pronósticos importados.

- **Autocontenidos (04, 05, 06).** Cada celda escribe el proceso paso a paso
  (ETL desde `data/raw/m5` y `data/raw/fred`, alineación macro con rezago,
  features, splits, modelos, WRMSSE de 12 niveles, gate y bootstrap) sobre
  las 8.230 series de `FOODS_3`. No importan `src.data`, `src.features`,
  `src.models` ni `src.evaluation`; solo leen constantes de `src/config.py`.
  Única excepción: una celda final de verificación cruzada, apagada por
  defecto (`NB_CROSSCHECK=1`), que importa `src/` y compara cifras clave.
- **Reparto.** `04` = del dato crudo a los baselines (SeasonalNaive,
  LightGBM A/B/C, selección filtro MI para la Config. C, gate S3, bootstrap,
  test único); `05` = TFT A/B (dataset Nixtla, mini-HPO con Optuna,
  validación y test con 3 semillas, gate y H₁); `06` = diagnóstico macro
  (H-24). `06` no reentrena: lee los pronósticos que escriben `04` y `05`, así
  que el orden de ejecución es 04 → 05 → 06.
- **Salidas.** Solo en `results/notebooks_dev/{04,05,06}/` (ignorado por
  git); nunca en `results/` oficial, `data/processed/forecasts/` ni `mlruns/`.
  No tocan el centinela `results/test_results.csv` (D-21 del run full).
- **Decisiones del usuario para la versión dev:** (i) WRMSSE sobre la
  jerarquía propia de `FOODS_3` (12 niveles, pesos que suman 1 por nivel),
  **no comparable en nivel absoluto** con el 0,2847 del ensayo dev del repo,
  que usó escalas y pesos del M5 completo (`from_artifact`); (ii) early
  stopping de LightGBM con holdout = últimos 56 días de train (aplica H-15;
  el S3 del repo paraba sobre las 13 ventanas de 2015, disponible como
  `LGBM_ES_MODE="val_windows"`); (iii) TFT final con los hiperparámetros de
  H-21 (`USE_REPO_HPARAMS=True`), con un mini-HPO de 6 trials solo para
  documentar el método; (iv) la predicción del TFT usa ≥ `input_size` días de
  historia (corrige el candidato H-25).
- **Presupuesto reducido y documentado** en la celda de parámetros de cada
  notebook (p. ej. TFT 600 pasos en vez de 3.000, validación cada 100 pasos;
  perfil CPU automático de humo, no reportable).
- **`src/` sigue siendo la fuente de verdad del run full**; `04b` no cambia:
  sigue leyendo los artefactos del run full y sirve de contraste con el
  subset.
- **Ejecución.** En el servidor con `jupyter nbconvert --execute --inplace`;
  se commitean con sus salidas (ver `docs/SERVIDOR.md`).
- **Mapa.** `04_baseline_experiments` = baselines autocontenidos en
  `FOODS_3`; `04b_baseline_full_results` = run completo + test (gate NO
  CUMPLE, B +1,60%; bootstrap sin significancia; `regression` −1,05% en
  validación → +2,50% en test); `05_dl_experiments` = TFT A/B autocontenido
  en `FOODS_3`; `06_macro_shift_diagnostic` = diagnóstico H-24 en `FOODS_3`.
- **Política anterior (superada):** los notebooks solo leían artefactos,
  llamaban a los módulos sin duplicar lógica y tenían `NB_RECOMPUTE=1`. Se
  mantiene únicamente en `04b`.
- **Contraste dev vs. full (registrado en 04b).** Con tweedie los 12 niveles
  cambian de signo (L1 −13,4% → +8,2%). `FOODS_3` es el 27,0% de las series,
  el 26,6% de las filas de train y el 36,7% del peso del WRMSSE completo. En
  dev, L1/L4/L5 coinciden porque son la misma serie total de `FOODS_3`.

---

## D-30 · Diseño preregistrado de S5: reconciliación jerárquica

**Sprint S5 (2026-10-11) · Decisión de diseño experimental, preregistrada
antes de ver cualquier resultado reconciliado** (decisiones del usuario del
2026-10-11; pendiente de validación del director)

**Punto de partida.** `WrmsseEvaluator.evaluate` recibe pronósticos de la hoja
(L12) y los agrega a los 12 niveles. **Todos los WRMSSE reportados en S3/S4
son, por construcción, bottom-up.** Para que top-down y MinT signifiquen algo
hacen falta pronósticos base propios en los nodos agregados.

1. **Pronósticos base.**
   - L12 (30.490 series): los pronósticos oficiales ya existentes en
     `data/processed/forecasts/`, sin reentrenar ni volver a predecir.
   - L1–L11 (12.350 series agregadas): **AutoETS** de `statsforecast`
     (`season_length=7`, selección automática del modelo). Se reajusta en
     cada origen T de las 13 ventanas de validación y las 5 de test, sobre las
     ventas agregadas desde `MODEL_TRAIN_START_EFFECTIVE` (D-16) hasta T
     inclusive, con h = 28. Los valores negativos se recortan a 0.
   - **Sin macro.** Las mismas bases agregadas sirven a A y a B, así que la
     diferencia entre A y B entra solo por la hoja.
2. **Modelos reconciliados (4):** TFT A y TFT B (ensambles de 3 semillas, H-22/
   H-23) y LightGBM A y B tweedie (H-16/H-23).
3. **Estrategias:**
   - **Base:** incoherente. Cada nivel se evalúa con su propio pronóstico base.
     Es una referencia, no una estrategia.
   - **BU (bottom-up):** reproduce exactamente los WRMSSE oficiales. Es la
     verificación de integridad (assert).
   - **TD (top-down):** `TopDownSparse(method="forecast_proportions")` de
     `hierarchicalforecast` 1.5.1. La jerarquía del M5 es agrupada y no
     estricta, así que se aplica sobre el árbol estricto L1 → L2 → L3 → L8 →
     L9 → L12 (total → estado → tienda → tienda × categoría → tienda ×
     departamento → ítem × tienda). Los niveles L4–L7, L10 y L11 se obtienen
     sumando la hoja reconciliada. Referencia adicional, igual para todos los
     modelos: `average_proportions` sobre los 365 días previos a T.
   - **MinT-OLS** y **MinT-WLS** (`wls_struct`): `MinTraceSparse` sobre la
     estructura agrupada completa de 12 niveles (42.840 nodos).
   - **Excluidos, con justificación técnica:**
     - `wls_var`/`mint_shrink` necesitan residuos in-sample de los 42.840
       nodos. TFT y LightGBM no los producen para la hoja.
     - `mint_shrink`, además, necesita una covarianza densa de 42.840² (~14,7
       GB en float64).
4. **No negatividad.** Tras reconciliar, la hoja se recorta a 0. Los niveles
   superiores se recalculan por suma, así que el resultado sigue siendo
   coherente.
5. **Métrica.** WRMSSE de 12 niveles (D-20, `from_artifact` con `scope`
   `validation`/`test`), global y por nivel. Las estrategias coherentes se
   evalúan con su hoja reconciliada. Base se evalúa nivel a nivel.
6. **Análisis en validación 2015 (primarios).**
   - (a) Matriz modelo × estrategia y heatmap.
   - (b) Para cada modelo, cada estrategia frente a BU, con bootstrap pareado
     (D-25).
   - (c) A frente a B bajo cada estrategia: ¿cambia el veredicto de H₁ cuando
     las bases agregadas son comunes?
   - (d) Ganancia de coherencia frente a pérdida por nivel (plan, S5.5).
   - **Regla de selección:** la mejor estrategia de cada modelo es la de menor
     WRMSSE de validación.
7. **Test 2016: una sola evaluación de S5** con centinela propio
   (`results/reconciliation_test.csv`) y `--allow-test`, como en D-21. Se
   evalúan **todas** las combinaciones modelo × estrategia declaradas aquí, no
   solo la elegida, para no seleccionar a posteriori. Es un análisis
   secundario: **no sustituye el veredicto de H₁ de S4** (H-23).
8. **H-25.** S5 usa los pronósticos oficiales del TFT (historia de 112 días).
   Aparte se deja un script de servidor que vuelve a predecir los 12 modelos
   TFT guardados con `input_size=168`, sin reentrenar, como análisis de
   sensibilidad declarado. Si se incluye en la disertación lo deciden el
   usuario y el director.
9. **Ejecución.** El cómputo pesado (AutoETS en 12.350 series × 18 orígenes y
   MinT sobre 42.840 nodos) corre solo en el servidor (`docs/SERVIDOR.md`). En
   local solo hay humo sobre `FOODS_3`, que no es reportable.
10. **Notebook.** `07_reconciliation.ipynb`, autocontenido sobre `FOODS_3`
    según D-29: reconcilia los pronósticos dev que escriben `04`/`05` en
    `results/notebooks_dev/`. El orden pasa a ser 04 → 05 → 06/07.

**Hipótesis de trabajo (no es una hipótesis formal de la disertación):** el
daño de la macro se concentra en L1–L9 (H-22/H-23/H-26). Una reconciliación que
combine la hoja con bases agregadas comunes y sin macro podría atenuarlo. Si
la brecha A/B se reduce con MinT/TD, el daño estaría en la coherencia
agregada; si no, la reconciliación no lo corrige.

**Implementación (2026-10-11): precisiones técnicas que no cambian el diseño
preregistrado.**

- **Código.** `src/reconciliation/base_ets.py` (bases AutoETS),
  `src/reconciliation/hierarchical_reconciliation.py` (estrategias,
  evaluación, bootstrap, heatmap y centinela de test) y
  `tests/test_reconciliation.py` (33 tests, cobertura del ~95–97% en los dos
  módulos).
- **Refinamiento de MinT.** `MinTraceSparse` resuelve el sistema con
  `bicgstab` a una tolerancia relativa de 1e-5. En la estructura completa
  (42.840 × 30.490, datos aleatorios) eso dejaba errores de hasta ~5 unidades
  en MinT-OLS frente a la solución exacta. Se añaden 2 pasos de refinamiento
  iterativo con el mismo operador (`x += P(y − Sx)`, `_MINT_REFINE_STEPS=2`),
  y el residuo relativo baja a ~1e-11. El estimador sigue siendo MinT-OLS/WLS:
  solo se corrige la imprecisión numérica del solver.
- **BU y Base no se recortan a 0 ni se escriben como parquet.** BU tiene que
  reproducir el oficial al bit (assert < 1e-9) y Base es incoherente por
  definición. El recorte a ≥ 0 (punto 4) se aplica a TD, TD_avg y MinT, que
  son los que se escriben en `data/processed/forecasts/reconciled/`.
- **Respaldo de AutoETS.** `fallback_model=Naive()`: si el ajuste de una serie
  falla, no se cae el run. Si quedan NaN tras ajustar, aborta. El ETS de test
  exige `--allow-test`. Cada origen se guarda como parcial reanudable en
  `ets_levels_{split}_parts/`.
- **TD_avg es idéntico en los cuatro modelos.** Su contraste A frente a B es
  degenerado (Δ = 0, `degenerate: true` en el JSON) y queda fuera de la
  lectura de "brecha A/B".
- **Convención del bootstrap:** Δ = WRMSSE(tratamiento) − WRMSSE(referencia).
  En "estrategia frente a BU", Δ < 0 significa que la estrategia mejora; en
  "A frente a B", Δ = B − A.
- **Humo dev (`FOODS_3`, 2 ventanas, NO reportable).** BU de LightGBM A/B ≈
  0,61/0,63, frente a ≈ 0,77–0,87 de Base/TD/MinT. Las bases AutoETS
  agregadas parecen bastante peores que la agregación de la hoja, así que es
  posible que MinT empeore a BU. El resultado real lo dará el run del
  servidor, sin cambiar este diseño.
- **Notebook `07_reconciliation.ipynb`.** Autocontenido (D-29) y verificado
  con datos sintéticos a escala completa. En `FOODS_3` hay niveles repetidos
  (L1 = L4 = L5, L2 = L6 = L7, L3 = L8 = L9): AutoETS se ajusta solo en las
  3.306 series distintas y se copia a los niveles repetidos. Con
  `NB_CROSSCHECK=1`, TD/TD_avg/MinT del notebook coinciden con `src/` hasta
  7e-14.
- **H-25 (punto 8).** `src/models/tft_repredict.py` lee el `input_size` del
  modelo cargado (aborta si no es 168) y escribe en
  `data/processed/forecasts/h25/`, `results/h25_sensitivity_{split}.csv` y
  `results/h25_bootstrap_{split}.json`. En test tiene centinela propio
  (`results/h25_sensitivity_test.csv`). `run_experiment` de `tft.py` **no** se
  corrige: depende de la decisión del director (H-25).

**Resultados (2026-10-12):** ver **H-27** (reconciliación, val y test
consumido) y **H-28** (sensibilidad H-25 en validación).

---

## D-31 · Cierre de H-25: corrección en `src/` y sensibilidad en test preregistrada

**Sprint S5 (2026-10-13) · Decisión del usuario, preregistrada antes de
correr `make tft-h25-test`** (pendiente de validación del director)

1. **Corrección del código.** `run_experiment` (`src/models/tft.py`) pasa a
   `predict_windows` el `input_size` efectivo del modelo entrenado, en vez de
   dejar el valor por defecto de `TFT_PARAMS` (112). Un test de regresión
   comprueba que la historia que llega a la predicción tiene la longitud del
   `input_size` del modelo.
   - **Solo afecta a runs futuros.** Los resultados oficiales de H-22/H-23 se
     generaron con el defecto, en los commits `facc77c` (val) y `cd4253d`
     (test). Para reproducirlos bit a bit hay que usar esos commits.
   - `src/models/tft_repredict.py` ya fijaba `input_size=168` y no cambia.
2. **Sensibilidad H-25 en test: se corre una sola vez** (`make tft-h25-test`,
   centinela `results/h25_sensitivity_test.csv`), con el mismo análisis que
   H-28: WRMSSE por semilla y ensamble, Δ por nivel y bootstrap pareado A/B
   (D-25, 1.000 réplicas, semilla 42).
3. **Lectura fijada antes de ver el resultado.** El veredicto de H₁ es el de
   H-23 y **no cambia** con esta sensibilidad, que es un análisis de
   robustez y no un segundo test confirmatorio.
   - Si el IC 95% de B − A queda **enteramente positivo**, el rechazo de H₁ es
     robusto al defecto.
   - Si el IC **contiene 0**, se declara que el daño en test puede deberse en
     parte al defecto: H₁ sigue rechazada formalmente (H-23), pero la magnitud
     del +24,4% se reporta como no robusta.
   - Si **B es mejor que A** con IC enteramente negativo, se reporta como
     contradicción explícita entre el resultado preregistrado y la
     sensibilidad, y como limitación principal. No se reinterpreta H₁.
4. **Presentación en la disertación.** H-23 es el resultado principal de RQ1.
   H-28 (val y test) va en una subsección de robustez, que declara el defecto,
   cómo se detectó, cómo se cuantificó y su efecto sobre la magnitud y el
   signo.

**Resultado (test corrido el 2026-10-14, commit `9759b0b`; ver H-28):** la
brecha es +6,3%, con IC 95% [+0,036; +0,047] enteramente positivo. Aplica el
primer caso del punto 3: **el rechazo de H₁ es robusto al defecto** y la
magnitud se reporta corregida.

---

## D-32 · Enmienda de alcance: se retira la API REST (S6) y, con ella, RQ2/H₂

**Sprint S6 (2026-10-13) · Decisión del usuario por calendario. Enmienda
ACEPTADA por el director (2026-10-13)**; mismo procedimiento que D-22

**Qué se retira.** El entregable (2) del plan (API REST FastAPI con latencia
p95 < 200 ms, Docker y benchmark con locust), el sprint S6 completo y la
pregunta de diseño RQ2 con su hipótesis H₂ (latencia p95 < 200 ms y tiempo
de reproducción completa < 4 h).

**Por qué.** S6 debía cerrar el 2026-10-13 sin haber empezado, y S7
(escritura, 14-oct a 3-nov) no admite más retraso. La API no aporta evidencia
a RQ1 ni a la reconciliación (S5), que son el núcleo de la disertación. Por
tanto, se prioriza escribir con los resultados ya cerrados (S1–S5).

**Qué se mantiene.** El carácter **reproducible** del framework se sostiene
como propiedad documentada, no como hipótesis contrastada: pipeline con
Makefile, semillas fijas, tests (cobertura > 80%), artefactos versionados,
centinelas de test y los tiempos de cómputo ya medidos en el servidor
(`docs/SERVIDOR.md`). No se hace ninguna medición nueva de T_rep.

**Consecuencias.**
- `src/api/` se elimina. `fastapi`, `uvicorn` y `locust` salen de
  `environment.yml`, y `src/api/main.py`, de la configuración de cobertura.
- El título y los objetivos que hablan de un framework "end-to-end" se leen
  como pipeline de datos → features → modelos → evaluación → reconciliación,
  sin capa de serving.
- El cronograma pasa a S5 (cerrado) → S7 (escritura) → S8 (defensa). S6
  queda marcado como "Retirado (D-32)" y no se renumera.
- Limitación a declarar en la disertación: no se evalúa la viabilidad
  operativa de inferencia en producción. Queda como trabajo futuro.

---

## Referencias cruzadas con la matriz de riesgos

| Riesgo | Estado tras S1 | Actualización S2 | Actualización S3 | Actualización S3 (run full, 2026-10-03) |
|--------|----------------|-------------------|-------------------|-----------------------------------------|
| **R02** FRED API rate limiting | Mitigado: 20 series cacheadas en `data/raw/fred/`, pipeline idempotente | Sin cambios | Sin cambios | Sin cambios |
| **R06** Coste de cómputo | Mitigado: subset `FOODS_3` disponible desde S1 (ver D-05) | **Ejecutado de verdad** (ver H-06): `m5_long_dev/`, `feature_store_dev/` y `features_final_dev/` confirmados en disco | **Presupuesto medido, no estimado**: 7 modelos estadísticos ≈18,8 h sobre el M5 completo × 13 ventanas (AutoARIMA solo, 12,61 h); pico de RAM de la Config. B extrapolado a ~52 GB sobre el M5 completo (medido 13,9 GB sobre 6,9 M filas de dev), por encima de los 31 GB de la máquina local — el servidor de la universidad necesita ≥64 GB o trocear la carga. Palanca de recorte disponible: 13→4 orígenes de validación divide el coste ×3,25 sin invalidar H₁ (el bootstrap remuestrea series, no ventanas) | **Cifras medidas, no extrapoladas** (H-17): run completo en ~22 min (SeasonalNaive 138,9 s; LightGBM 98-183 s por run) y pico de RAM máximo de 30,5 GB (B/regression), frente a las ~18,8 h / ~52 GB previstas; requisito corregido a ≥40 GB para S3. La palanca 13→4 orígenes ya no es necesaria. Memoria y tiempo de S4 (TFT/GPU) se miden aparte |
| **R07** Look-ahead bias | **Mitigado y verificado**: 0 fugas en 59,2 M filas (ver D-02). Falta la revisión cruzada con el director antes de S3 | **Mitigado también en su vertiente endógena**: `assert_series_ordered` + `causal_expr(offset ≥ 1)` sobre `sales_lag_*`/`sales_roll_*` (D-12), verificado con tres mecanismos independientes V1 (nulos exactos), V2 (recomputación numpy) y V3 (cota causal + `macro_source_month` tras el re-particionado) sobre las 59.181.090 filas de `features_final/`. Revisión cruzada con el director sigue pendiente antes de S3 | **R07 cubre ahora también la disponibilidad macro a horizonte de pronóstico** (H-09): la causalidad de tabla que D-02/D-12 garantizan no bastaba para un pronóstico DIRECTO a h=28 — corregido con `MACRO_MODEL_LAG_MONTHS=2` (D-15) y verificado con `assert_macro_available_at_origin` sobre las ventanas reales de `src/models/splits.py`. La revisión cruzada con el director sigue pendiente y ahora incluye explícitamente H-09 (ver `INFORME_AVANCE_DIRECTOR.md` §5) | Sin cambios; la revisión cruzada (R07/H-09) sigue pendiente y es requisito para cerrar S3 formalmente |
| **R01** Disponibilidad del M5 | Sin cambios: dataset descargado y con checksums MD5 | Sin cambios | Sin cambios | Sin cambios |
| **R04** Resultado nulo/negativo de H₁ | Sin evidencia aún | Sin evidencia aún | Sin evidencia aún | **Se materializa en los baselines**: [GATE] NO CUMPLE sobre el M5 completo (B +1,60% y C +2,42% peor que A con tweedie; B −1,05% con regression), contrario a dev (H-16). Tratado como *null finding*, no como error; D-24 propone no bloquear S4 ni redefinir B a posteriori, y D-25 cierra la significancia con bootstrap. **Reconfirmado en el TFT (H-22/H-23)**: B +27,5% peor que A en validación y +24,4% en test 2016 (IC 95% [+0,156; +0,190]); H₁ rechazada. **S5 (H-27/H-28, 2026-10-12):** la reconciliación no lo revierte (B reconciliado sigue peor que A con BU) y la sensibilidad H-25 reduce la brecha a +11,2% (val) y +6,3% (test, D-31), sin cambiar el signo ni la significancia |
| **R03** GPU disponible para S4 | Sin evidencia aún | Sin evidencia aún | Sin evidencia aún | **Mitigado (2026-10-04)**: GPU confirmada en el servidor universitario, NVIDIA H200 (141 GB HBM3e). Pendiente solo reinstalar torch con CUDA según `environment.yml` y verificar `torch.cuda.is_available()` al arrancar S4 |

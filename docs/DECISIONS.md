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

## Referencias cruzadas con la matriz de riesgos

| Riesgo | Estado tras S1 | Actualización S2 | Actualización S3 |
|--------|----------------|-------------------|-------------------|
| **R02** FRED API rate limiting | Mitigado: 20 series cacheadas en `data/raw/fred/`, pipeline idempotente | Sin cambios | Sin cambios |
| **R06** Coste de cómputo | Mitigado: subset `FOODS_3` disponible desde S1 (ver D-05) | **Ejecutado de verdad** (ver H-06): `m5_long_dev/`, `feature_store_dev/` y `features_final_dev/` confirmados en disco | **Presupuesto medido, no estimado**: 7 modelos estadísticos ≈18,8 h sobre el M5 completo × 13 ventanas (AutoARIMA solo, 12,61 h); pico de RAM de la Config. B extrapolado a ~52 GB sobre el M5 completo (medido 13,9 GB sobre 6,9 M filas de dev), por encima de los 31 GB de la máquina local — el servidor de la universidad necesita ≥64 GB o trocear la carga. Palanca de recorte disponible: 13→4 orígenes de validación divide el coste ×3,25 sin invalidar H₁ (el bootstrap remuestrea series, no ventanas) |
| **R07** Look-ahead bias | **Mitigado y verificado**: 0 fugas en 59,2 M filas (ver D-02). Falta la revisión cruzada con el director antes de S3 | **Mitigado también en su vertiente endógena**: `assert_series_ordered` + `causal_expr(offset ≥ 1)` sobre `sales_lag_*`/`sales_roll_*` (D-12), verificado con tres mecanismos independientes V1 (nulos exactos), V2 (recomputación numpy) y V3 (cota causal + `macro_source_month` tras el re-particionado) sobre las 59.181.090 filas de `features_final/`. Revisión cruzada con el director sigue pendiente antes de S3 | **R07 cubre ahora también la disponibilidad macro a horizonte de pronóstico** (H-09): la causalidad de tabla que D-02/D-12 garantizan no bastaba para un pronóstico DIRECTO a h=28 — corregido con `MACRO_MODEL_LAG_MONTHS=2` (D-15) y verificado con `assert_macro_available_at_origin` sobre las ventanas reales de `src/models/splits.py`. La revisión cruzada con el director sigue pendiente y ahora incluye explícitamente H-09 (ver `INFORME_AVANCE_DIRECTOR.md` §5) |
| **R01** Disponibilidad del M5 | Sin cambios: dataset descargado y con checksums MD5 | Sin cambios | Sin cambios |

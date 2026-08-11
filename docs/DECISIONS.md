# Registro de Decisiones y Hallazgos

Decisiones de diseño y hallazgos que **no se deducen leyendo el código**: el
porqué detrás de cada elección, y los problemas descubiertos al implementar
que afectan al diseño experimental de la disertación.

Cada entrada indica el sprint en que se tomó, para poder reconstruir el
razonamiento cuando llegue la redacción del Capítulo 3 (Metodología).

---

## H-01 · El test set pierde 28 días: los datos públicos terminan antes

**Sprint S1 · Estado: pendiente de decisión del director · Impacto: ALTO**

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

**Decisión pendiente — dos opciones:**

1. Declarar el test como 2016-01-01 → 2016-05-22 en la metodología. Son 5
   ventanas completas de h = 28, suficiente para la evaluación. Coste: cero.
2. Recuperar los 28 días finales del repositorio oficial `M5-methods` en
   GitHub, que publicó el ground truth tras la competición. Permite reportar
   el horizonte oficial completo y comparar con la tabla de resultados del
   paper de Makridakis et al. (2022).

La opción 2 es preferible si se quiere comparabilidad directa con la
literatura del M5. **Debe resolverse antes de S3**, porque a partir de ahí el
test set queda congelado.

---

## H-02 · La API del Census Bureau exige clave desde 2026

**Sprint S1 · Estado: mitigado, clave pendiente · Impacto: MEDIO**

La API MARTS del Census era de acceso libre para volúmenes bajos. Desde 2026
exige clave: sin ella responde **HTTP 200 con una página HTML "Missing Key"**,
no un código de error. El fallo llegaba al pipeline como
`Expecting value: line 1 column 1`, que no dice nada sobre la causa.

**Qué se hizo:** `etl_census.py` detecta el cuerpo no-JSON y lo convierte en un
mensaje accionable. Si la API no responde, degrada al espejo de FRED (`RSXFS`,
que es el mismo dato redistribuido) y registra la fuente efectivamente usada en
`data/raw/census/provenance.json`. El pipeline nunca queda bloqueado y el
origen del dato nunca es ambiguo al redactar los resultados.

**Pendiente:** solicitar la clave gratuita en
<https://api.census.gov/data/key_signup.html> y definir `CENSUS_API_KEY` en
`.env`. Mientras tanto el proyecto opera con `source: "fred_mirror"`, lo cual
es funcionalmente correcto pero no cumple el objetivo declarado en el plan de
tener una fuente independiente auditable.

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

## Referencias cruzadas con la matriz de riesgos

| Riesgo | Estado tras S1 |
|--------|----------------|
| **R02** FRED API rate limiting | Mitigado: 20 series cacheadas en `data/raw/fred/`, pipeline idempotente |
| **R06** Coste de cómputo | Mitigado: subset `FOODS_3` disponible desde S1 (ver D-05) |
| **R07** Look-ahead bias | **Mitigado y verificado**: 0 fugas en 59,2 M filas (ver D-02). Falta la revisión cruzada con el director antes de S3 |
| **R01** Disponibilidad del M5 | Sin cambios: dataset descargado y con checksums MD5 |

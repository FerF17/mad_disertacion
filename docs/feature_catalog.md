# Catálogo de Features — `features_final` (Sprint S2)

> Generado automáticamente por `python -m src.features.catalog` desde `src/features/registry.py`. **No editar a mano**: cualquier cambio debe hacerse en el registro y regenerarse con `make feature-catalog`.
>
> Generado: 2026-09-13T22:31:32 · 90 columnas derivadas (29 sales + 12 calendario + 3 banderas + 46 macro derivada).

## Sales causales — familia H1 (autoregresivo, un paso)

| Columna | Tipo | Offset | Window | min_available_lag | Warmup | % nulos |
|---|---|---:|---:|---:|---:|---:|
| `sales_lag_1` | Int16 | 1 | 1 | 1 | 1 | 0.0515% |
| `sales_lag_7` | Int16 | 7 | 1 | 7 | 7 | 0.3606% |
| `sales_lag_14` | Int16 | 14 | 1 | 14 | 14 | 0.7213% |
| `sales_roll_mean_7` | Float32 | 1 | 7 | 1 | 7 | 0.3606% |
| `sales_roll_std_7` | Float32 | 1 | 7 | 1 | 7 | 0.3606% |
| `sales_roll_q25_7` | Float32 | 1 | 7 | 1 | 7 | 0.3606% |
| `sales_roll_q75_7` | Float32 | 1 | 7 | 1 | 7 | 0.3606% |
| `sales_roll_mean_14` | Float32 | 1 | 14 | 1 | 14 | 0.7213% |
| `sales_roll_std_14` | Float32 | 1 | 14 | 1 | 14 | 0.7213% |
| `sales_roll_q25_14` | Float32 | 1 | 14 | 1 | 14 | 0.7213% |
| `sales_roll_q75_14` | Float32 | 1 | 14 | 1 | 14 | 0.7213% |
| `sales_roll_mean_28` | Float32 | 1 | 28 | 1 | 28 | 1.4426% |
| `sales_roll_std_28` | Float32 | 1 | 28 | 1 | 28 | 1.4426% |
| `sales_roll_q25_28` | Float32 | 1 | 28 | 1 | 28 | 1.4426% |
| `sales_roll_q75_28` | Float32 | 1 | 28 | 1 | 28 | 1.4426% |

### Justificación

**`sales_lag_1`**

Persistencia de corto plazo: input autoregresivo canónico de cualquier modelo de demanda (Salinas et al., 2020).

**`sales_lag_7`**

Estacionalidad semanal: mismo día de la semana que t, un ciclo semanal dominante en el M5 (fines de semana con demanda sistemáticamente distinta a los días laborables).

**`sales_lag_14`**

Segunda armónica del ciclo semanal: permite distinguir tendencia local de ruido semanal, que un único lag_7 no puede separar por sí solo.

**`sales_roll_mean_7`, `sales_roll_mean_14`, `sales_roll_mean_28`**

Nivel local de la demanda: estimador implícito de los métodos de suavizado exponencial (media móvil como aproximación al nivel del modelo de espacio de estados).

**`sales_roll_std_7`, `sales_roll_std_14`, `sales_roll_std_28`**

Volatilidad local. Crítica porque el RMSSE del M5 escala el error por la variabilidad de las primeras diferencias de la serie: una serie con sigma local alta es intrínsecamente más difícil de pronosticar, con independencia del modelo.

**`sales_roll_q25_7`, `sales_roll_q25_14`, `sales_roll_q25_28`**

Robusto a outliers de promoción, a diferencia de la media. En series intermitentes (frecuente en FOODS_3) q25 es a menudo 0 e informa directamente de la tasa de ceros local de la ventana.

**`sales_roll_q75_7`, `sales_roll_q75_14`, `sales_roll_q75_28`**

Robusto a outliers de promoción, a diferencia de la media. Junto a q25 forma un IQR implícito: dispersión local no contaminada por los picos de una promoción puntual, a diferencia de std.

## Sales causales — familia H28 (pronóstico directo h=28)

| Columna | Tipo | Offset | Window | min_available_lag | Warmup | % nulos |
|---|---|---:|---:|---:|---:|---:|
| `sales_lag_28` | Int16 | 28 | 1 | 28 | 28 | 1.4426% |
| `sales_lag_365` | Int16 | 365 | 1 | 365 | 365 | 18.8047% |
| `sales_roll_mean_7_h28` | Float32 | 28 | 7 | 28 | 34 | 1.7517% |
| `sales_roll_std_7_h28` | Float32 | 28 | 7 | 28 | 34 | 1.7517% |
| `sales_roll_q25_7_h28` | Float32 | 28 | 7 | 28 | 34 | 1.7517% |
| `sales_roll_q75_7_h28` | Float32 | 28 | 7 | 28 | 34 | 1.7517% |
| `sales_roll_mean_14_h28` | Float32 | 28 | 14 | 28 | 41 | 2.1123% |
| `sales_roll_std_14_h28` | Float32 | 28 | 14 | 28 | 41 | 2.1123% |
| `sales_roll_q25_14_h28` | Float32 | 28 | 14 | 28 | 41 | 2.1123% |
| `sales_roll_q75_14_h28` | Float32 | 28 | 14 | 28 | 41 | 2.1123% |
| `sales_roll_mean_28_h28` | Float32 | 28 | 28 | 28 | 55 | 2.8336% |
| `sales_roll_std_28_h28` | Float32 | 28 | 28 | 28 | 55 | 2.8336% |
| `sales_roll_q25_28_h28` | Float32 | 28 | 28 | 28 | 55 | 2.8336% |
| `sales_roll_q75_28_h28` | Float32 | 28 | 28 | 28 | 55 | 2.8336% |

### Justificación

**`sales_lag_28`**

Ciclo de 4 semanas, aproximadamente coincidente con el ciclo mensual de nómina y de beneficios SNAP; además coincide numéricamente con el horizonte oficial de pronóstico h=28 del M5.

**`sales_lag_365`**

Estacionalidad anual, confirmada por descomposición STL en el EDA del Sprint S0.

**`sales_roll_mean_7_h28`, `sales_roll_mean_14_h28`, `sales_roll_mean_28_h28`**

Nivel local de la demanda: estimador implícito de los métodos de suavizado exponencial (media móvil como aproximación al nivel del modelo de espacio de estados). Familia H28: es una de las únicas estadísticas de la serie utilizable por un modelo de pronóstico directo a h=28 en cada uno de sus 28 pasos, porque su ventana termina FEATURE_HORIZON_SAFE_OFFSET días antes de t.

**`sales_roll_std_7_h28`, `sales_roll_std_14_h28`, `sales_roll_std_28_h28`**

Volatilidad local. Crítica porque el RMSSE del M5 escala el error por la variabilidad de las primeras diferencias de la serie: una serie con sigma local alta es intrínsecamente más difícil de pronosticar, con independencia del modelo. Familia H28: es una de las únicas estadísticas de la serie utilizable por un modelo de pronóstico directo a h=28 en cada uno de sus 28 pasos, porque su ventana termina FEATURE_HORIZON_SAFE_OFFSET días antes de t.

**`sales_roll_q25_7_h28`, `sales_roll_q25_14_h28`, `sales_roll_q25_28_h28`**

Robusto a outliers de promoción, a diferencia de la media. En series intermitentes (frecuente en FOODS_3) q25 es a menudo 0 e informa directamente de la tasa de ceros local de la ventana. Familia H28: es una de las únicas estadísticas de la serie utilizable por un modelo de pronóstico directo a h=28 en cada uno de sus 28 pasos, porque su ventana termina FEATURE_HORIZON_SAFE_OFFSET días antes de t.

**`sales_roll_q75_7_h28`, `sales_roll_q75_14_h28`, `sales_roll_q75_28_h28`**

Robusto a outliers de promoción, a diferencia de la media. Junto a q25 forma un IQR implícito: dispersión local no contaminada por los picos de una promoción puntual, a diferencia de std. Familia H28: es una de las únicas estadísticas de la serie utilizable por un modelo de pronóstico directo a h=28 en cada uno de sus 28 pasos, porque su ventana termina FEATURE_HORIZON_SAFE_OFFSET días antes de t.

## Calendario — known future covariates

| Columna | Tipo | % nulos |
|---|---|---:|
| `day_of_month` | Int8 | 0.0000% |
| `week_of_year` | Int8 | 0.0000% |
| `day_of_year` | Int16 | 0.0000% |
| `is_weekend` | Int8 | 0.0000% |
| `is_event` | Int8 | 0.0000% |
| `n_events` | Int8 | 0.0000% |
| `days_to_next_event` | Int16 | 0.7213% |
| `days_since_last_event` | Int16 | 0.4122% |
| `wday_sin` | Float32 | 0.0000% |
| `wday_cos` | Float32 | 0.0000% |
| `woy_sin` | Float32 | 0.0000% |
| `woy_cos` | Float32 | 0.0000% |

### Justificación

**`day_of_month`**

Ciclo de nómina y de emisión de beneficios SNAP, concentrados en los primeros ~10 días del mes.

**`week_of_year`**

Posición en el ciclo anual a resolución más fina que `month`.

**`day_of_year`**

Resolución máxima del ciclo anual.

**`is_weekend`**

En el calendario del M5 `wday`=1 es sábado y 2 domingo; el efecto fin de semana es el más fuerte del dataset.

**`is_event`**

Indicador de evento especial, pedido explícitamente por el §4.3 del plan.

**`n_events`**

Distingue el día con doble evento (0,21% de los días, sobre el rango de ventas d_1..d_1941) de uno con un solo evento, algo que un booleano (`is_event`) colapsaría a la misma categoría.

**`days_to_next_event`**

Acumulación pre-festiva: la demanda sube ANTES del evento, no el día del evento. Este feature PARECE look-ahead y NO lo es: el calendario del M5 (calendar.csv) es una covariable conocida en el futuro — la fecha de Navidad de 2016 se conoce desde 2011. El look-ahead se define respecto del CONJUNTO DE INFORMACIÓN DISPONIBLE EN EL ORIGEN DE PRONÓSTICO, no respecto del reloj. Caveat técnico: en los últimos días del rango cubierto por calendar.csv no hay ningún evento futuro dentro de los datos descargados; en vez de inventar un tope arbitrario (p. ej. 60 días) se deja NULL, documentado y reflejado como columna nullable en el contrato — un tope escondería, sin decirlo, que la información se agotó.

**`days_since_last_event`**

Resaca post-festiva. Mismo argumento anti look-ahead que `days_to_next_event`: el calendario es una covariable conocida en el futuro, así que mirar hacia atrás dentro de ese calendario no es una fuga. Por simetría con el caveat de `days_to_next_event`, los primeros días del rango (antes del primer evento registrado, d_1..d_8 en el calendario M5) tampoco tienen un evento previo dentro de los datos y quedan NULL en vez de un tope arbitrario.

**`wday_sin`, `wday_cos`**

El TFT trata los reales linealmente; sin codificación cíclica la frontera wday 7→1 es una discontinuidad artificial de 6 unidades.

**`woy_sin`, `woy_cos`**

Idem que wday_sin/cos para la frontera semana 52→1.

## Banderas de régimen

| Columna | Tipo | % nulos |
|---|---|---:|
| `has_full_history` | Int8 | 0.0000% |
| `is_active` | Int8 | 0.0000% |
| `sell_price_available` | Int8 | 0.0000% |

### Justificación

**`has_full_history`**

Hace ejecutable la política de warm-up: `lag_365` deja nulos los primeros 365 días de cada serie. Evita que S3/S4 reimplementen el criterio.

**`is_active`**

Marca las filas posteriores a la introducción del ítem en esa tienda. Resuelve el 20,78% de `sell_price` nulo, que NO son datos faltantes sino filas anteriores a que el ítem existiera en esa tienda. Coincide con el denominador oficial del WRMSSE del M5, que arranca en la primera venta observada. Nota obligatoria: técnicamente el mínimo se toma sobre toda la serie, lo que ES uso de información futura desde el punto de vista de una fila temprana. Como se usa SOLO para excluir filas de entrenamiento y NUNCA como input del modelo, no sesga el pronóstico.

**`sell_price_available`**

Máscara explícita: permite a S4 imputar con un centinela sin perder la información de que era nulo.

## Macro derivada (z-score + YoY)

| Columna | Tipo | % nulos |
|---|---|---:|
| `fred_PCE_z` | Float32 | 0.0000% |
| `fred_PCE_yoy` | Float32 | 17.3622% |
| `fred_CPIAUCSL_z` | Float32 | 0.0000% |
| `fred_CPIAUCSL_yoy` | Float32 | 17.3622% |
| `fred_UNRATE_z` | Float32 | 0.0000% |
| `fred_UNRATE_yoy` | Float32 | 17.3622% |
| `fred_UMCSENT_z` | Float32 | 0.0000% |
| `fred_UMCSENT_yoy` | Float32 | 17.3622% |
| `fred_CSUSHPISA_z` | Float32 | 0.0000% |
| `fred_CSUSHPISA_yoy` | Float32 | 17.3622% |
| `fred_TOTALSL_z` | Float32 | 0.0000% |
| `fred_TOTALSL_yoy` | Float32 | 17.3622% |
| `fred_RSXFS_z` | Float32 | 0.0000% |
| `fred_RSXFS_yoy` | Float32 | 17.3622% |
| `fred_INDPRO_z` | Float32 | 0.0000% |
| `fred_INDPRO_yoy` | Float32 | 17.3622% |
| `fred_DSPIC96_z` | Float32 | 0.0000% |
| `fred_DSPIC96_yoy` | Float32 | 17.3622% |
| `fred_HOUST_z` | Float32 | 0.0000% |
| `fred_HOUST_yoy` | Float32 | 17.3622% |
| `fred_M2SL_z` | Float32 | 0.0000% |
| `fred_M2SL_yoy` | Float32 | 17.3622% |
| `fred_T10Y2Y_z` | Float32 | 0.0000% |
| `fred_T10Y2Y_yoy` | Float32 | 17.3622% |
| `fred_VIXCLS_z` | Float32 | 0.0000% |
| `fred_VIXCLS_yoy` | Float32 | 17.3622% |
| `fred_DCOILWTICO_z` | Float32 | 0.0000% |
| `fred_DCOILWTICO_yoy` | Float32 | 17.3622% |
| `fred_USEPUINDXD_z` | Float32 | 0.0000% |
| `fred_USEPUINDXD_yoy` | Float32 | 17.3622% |
| `fred_JTSJOL_z` | Float32 | 0.0000% |
| `fred_JTSJOL_yoy` | Float32 | 17.3622% |
| `fred_ISRATIO_z` | Float32 | 0.0000% |
| `fred_ISRATIO_yoy` | Float32 | 17.3622% |
| `fred_RETAILIMSA_z` | Float32 | 0.0000% |
| `fred_RETAILIMSA_yoy` | Float32 | 17.3622% |
| `fred_PPIFIS_z` | Float32 | 0.0000% |
| `fred_PPIFIS_yoy` | Float32 | 17.3622% |
| `fred_DTWEXBGS_z` | Float32 | 0.0000% |
| `fred_DTWEXBGS_yoy` | Float32 | 17.3622% |
| `census_marts_4451_z` | Float32 | 0.0000% |
| `census_marts_4451_yoy` | Float32 | 17.3622% |
| `census_marts_452_z` | Float32 | 0.0000% |
| `census_marts_452_yoy` | Float32 | 17.3622% |
| `census_marts_722_z` | Float32 | 0.0000% |
| `census_marts_722_yoy` | Float32 | 17.3622% |

### Justificación

**`fred_PCE_z`, `fred_CPIAUCSL_z`, `fred_UNRATE_z`, `fred_UMCSENT_z`, `fred_CSUSHPISA_z`, `fred_TOTALSL_z`, `fred_RSXFS_z`, `fred_INDPRO_z`, `fred_DSPIC96_z`, `fred_HOUST_z`, `fred_M2SL_z`, `fred_T10Y2Y_z`, `fred_VIXCLS_z`, `fred_DCOILWTICO_z`, `fred_USEPUINDXD_z`, `fred_JTSJOL_z`, `fred_ISRATIO_z`, `fred_RETAILIMSA_z`, `fred_PPIFIS_z`, `fred_DTWEXBGS_z`, `census_marts_4451_z`, `census_marts_452_z`, `census_marts_722_z`**

Las escalas macro difieren en varios órdenes de magnitud (UNRATE ~8 vs M2SL ~11.000); sin normalizar, el gating de selección de variables del TFT y la inicialización de pesos quedan dominados por la escala. Z-score con μ y σ calculados EXCLUSIVAMENTE sobre train (lo implementa src/features/scaling.py). Requerido por el §4.3 del plan.

**`fred_PCE_yoy`, `fred_CPIAUCSL_yoy`, `fred_UNRATE_yoy`, `fred_UMCSENT_yoy`, `fred_CSUSHPISA_yoy`, `fred_TOTALSL_yoy`, `fred_RSXFS_yoy`, `fred_INDPRO_yoy`, `fred_DSPIC96_yoy`, `fred_HOUST_yoy`, `fred_M2SL_yoy`, `fred_T10Y2Y_yoy`, `fred_VIXCLS_yoy`, `fred_DCOILWTICO_yoy`, `fred_USEPUINDXD_yoy`, `fred_JTSJOL_yoy`, `fred_ISRATIO_yoy`, `fred_RETAILIMSA_yoy`, `fred_PPIFIS_yoy`, `fred_DTWEXBGS_yoy`, `census_marts_4451_yoy`, `census_marts_452_yoy`, `census_marts_722_yoy`**

Las macro en nivel son no estacionarias y el TFT aprende peor de niveles tendenciales que de tasas; cambio logarítmico interanual log(x_t) − log(x_{t−12 meses}). Es el código de transformación estándar de FRED-MD (McCracken & Ng, 2020).

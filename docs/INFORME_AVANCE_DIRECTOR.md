# Informe de avance de la disertación

**Marco de predicción jerárquica de demanda con integración de variables macroeconómicas exógenas: un framework end-to-end reproducible sobre el M5 Dataset**

Fernando Escobar · Maestría en Ciencia de Datos, USFQ

Director: Alejandro Proaño · 26 de octubre de 2026

## 1. Resumen ejecutivo

La fase experimental de la disertación está concluida: datos, ingeniería de variables, modelos, evaluación estadística y reconciliación jerárquica se ejecutaron sobre el M5 completo. Con estos resultados inicio la redacción del manuscrito.

- **La pregunta principal tiene respuesta negativa.** Incorporar 20 indicadores macroeconómicos de FRED al Temporal Fusion Transformer (TFT) no reduce el error de pronóstico: lo aumenta de forma estadísticamente significativa. En el conjunto de prueba (2016), la configuración con macro es un 24,4 % peor que la configuración sin macro, con un IC 95 % enteramente positivo. **La hipótesis H₁ se rechaza.**
- **El resultado es robusto.** Se detectó un defecto en la predicción del TFT que inflaba la brecha. Una vez corregido, la brecha baja a +6,3 % en prueba, pero sigue siendo significativa: cambia la magnitud, no la conclusión.
- **El efecto se repite en otra familia de modelos.** LightGBM con macro también empeora en prueba (+4,4 %, significativo), aunque con un efecto mucho menor.
- **El daño se concentra en los niveles agregados** de la jerarquía (total, estado, tienda, categoría). En el nivel producto-tienda es casi nulo.
- **El mejor modelo es LightGBM sin macro** (WRMSSE de prueba 0,6461).
- **La reconciliación jerárquica no mejora a los modelos de ML.** Con bases estadísticas (AutoETS) en los agregados, la suma bottom-up es la mejor estrategia en tres de los cuatro modelos.

<!-- cols: 4.4,1.3,1.3 -->
| Indicador (WRMSSE, menor es mejor) | Validación 2015 | Prueba 2016 |
|---|---:|---:|
| TFT A, sin macro (ensamble de 3 semillas) | 0,7362 | 0,7068 |
| TFT B, con macro (ensamble de 3 semillas) | 0,9391 | 0,8793 |
| **Brecha B − A, evaluación principal** | **+27,5 %** | **+24,4 %** |
| Brecha B − A, con el defecto de predicción corregido | +11,2 % | +6,3 % |
| Mejor modelo: LightGBM A (tweedie) | 0,6540 | 0,6461 |

## 2. Pregunta de investigación y diseño experimental

**Pregunta principal.** ¿La incorporación de indicadores macroeconómicos de FRED en un TFT reduce de forma estadísticamente significativa el WRMSSE frente al mismo modelo sin dichas variables?

**Hipótesis.** H₁: WRMSSE(TFT B) < WRMSSE(TFT A), con p < 0,05 mediante bootstrap pareado de 1.000 réplicas. **Pregunta secundaria:** qué indicadores FRED aportan mayor poder predictivo incremental, medido con información mutua y SHAP.

El diseño es un experimento controlado: la arquitectura y los hiperparámetros se mantienen fijos y solo cambia el conjunto de variables de entrada. Así, cualquier diferencia de error se atribuye a la macro y no al ajuste del modelo.

<!-- cols: 1.1,3.6,2.2 -->
| Config. | Variables de entrada | Rol |
|---|---|---|
| A | Historia de ventas, calendario, precio y SNAP | Control |
| B | A + 20 indicadores FRED (z-score y variación interanual: 40 columnas) | Tratamiento |
| C | A + indicadores seleccionados por información mutua (2 superaron el filtro) | Pregunta secundaria, solo LightGBM |

- **Datos:** M5 de Walmart (30.490 series producto-tienda, 1.941 días y una jerarquía de 12 niveles con 42.840 series en total) y 20 indicadores de FRED.
- **Partición temporal:** entrenamiento 2011–2014, validación 2015 (13 orígenes rodantes) y prueba 2016 (5 orígenes, 143 días). El horizonte es de 28 días, el oficial del M5. No se usa validación cruzada aleatoria porque mezclaría pasado y futuro.
- **Métrica:** WRMSSE, la métrica oficial del M5, implementada y verificada desde cero. Pondera cada serie por su peso en ventas y promedia los 12 niveles de la jerarquía.
- **Evaluación:** el conjunto de prueba se evaluó una sola vez, con un bloqueo en el código que impide repetirla. Los criterios para interpretar cada análisis se fijaron antes de ver sus resultados.
- **Prevención de fuga de información en tres capas:** cada dato macro entra según su fecha real de publicación; las variables de ventas usan solo información disponible en el origen del pronóstico; y la macro lleva un rezago adicional de 2 meses para estar disponible en los 28 días del horizonte.

## 3. Trabajo realizado

<!-- cols: 2.2,5.0 -->
| Etapa | Contenido |
|---|---|
| Datos y variables | Pipeline ETL del M5 y FRED, Feature Store sin fuga de información (59 millones de filas × 123 columnas) y selección de la macro por información mutua |
| Modelos de referencia | SeasonalNaive y LightGBM en las configuraciones A, B y C sobre el M5 completo, con análisis SHAP |
| Deep learning | TFT en las configuraciones A y B, optimización de hiperparámetros con Optuna, tres semillas por configuración y prueba de H₁ |
| Diagnóstico | Análisis del desplazamiento de la macro y replicación independiente sobre un subconjunto (FOODS_3) |
| Reconciliación | Seis estrategias de reconciliación jerárquica y análisis de sensibilidad del defecto de predicción |

El repositorio cuenta con 696 pruebas automatizadas (83,47 % de cobertura), un Makefile que reproduce cada etapa y todos los resultados versionados. Los entrenamientos se ejecutaron en el servidor de la universidad (GPU NVIDIA H200).

## 4. Resultados

### 4.1 Prueba de H₁: la macro empeora el pronóstico

El TFT se entrenó con tres semillas por configuración, y el pronóstico final es el promedio de las tres. Los hiperparámetros se optimizaron con Optuna (35 ensayos) solo sobre la Config. A y se aplicaron sin cambios a B. Es una elección conservadora: si introduce algún sesgo, favorece a la configuración sin macro, nunca a la hipótesis. En validación, B ya resultó un 27,5 % peor; se pasó a la prueba sin modificar variables ni hiperparámetros, para no ajustar el experimento a posteriori.

<!-- cols: 2.6,1.3,1.3,1.4,2.0 -->
| Contraste en prueba 2016 | WRMSSE A | WRMSSE B | Δ (B − A) | IC 95 % de Δ |
|---|---:|---:|---:|---:|
| TFT (resultado principal) | 0,7068 | 0,8793 | +24,4 % | [+0,156; +0,190] |
| LightGBM tweedie | 0,6461 | 0,6744 | +4,4 % | [+0,022; +0,036] |
| LightGBM regression | 0,6476 | 0,6638 | +2,5 % | [+0,012; +0,021] |

En los tres contrastes el intervalo de confianza es enteramente positivo: la Config. B es significativamente peor. En el TFT, el orden A < B se mantiene en cada una de las tres semillas. LightGBM sin macro es el mejor modelo, y el TFT no supera a este modelo de árboles con el presupuesto de cómputo disponible.

![Figura 1. WRMSSE en prueba 2016 por modelo y configuración.](informe_director/figures/fig1_ranking_test.png "82")

### 4.2 Dónde se produce el daño

El aumento de error se concentra en los niveles agregados de la jerarquía (L1 a L9). En los niveles de producto (L10 a L12) es casi nulo. El patrón es el mismo en el TFT y en LightGBM, con distinta magnitud, y se mantiene después de corregir el defecto de predicción. La lectura es que la macro desplaza el pronóstico de muchas series en una dirección parecida: en cada producto ese error se pierde en el ruido, pero al sumar las series se acumula.

![Figura 2. Diferencia de WRMSSE (B − A) por nivel jerárquico en prueba 2016.](informe_director/figures/fig2_brecha_por_nivel.png "84")

Para entender por qué, se analizó el comportamiento de la macro en el periodo evaluado. En 2015–2016 las variables macro se movieron fuera del rango observado en entrenamiento: 24 de las 40 columnas salen de ese rango en prueba, con valores z de hasta 12,6 (índice del dólar). El modelo debe extrapolar a valores que nunca vio. Sin embargo, el sesgo común de nivel no explica por sí solo todo el daño, por lo que **el mecanismo exacto queda abierto** y se presentará como tal.

Una reimplementación independiente sobre el subconjunto FOODS_3 reproduce el resultado central: la macro empeora al TFT en validación (+26,6 %) y en prueba (+3,3 %), con significancia y sobre todo en los agregados.

### 4.3 Robustez: defecto en la predicción del TFT

Al reimplementar el proceso se detectó que el TFT se entrenó con 168 días de historia, pero predijo con 112. La librería completó con ceros los 56 días faltantes sin emitir ningún aviso. Como la prueba ya se había evaluado, no se repitió: se volvió a predecir desde los modelos guardados, sin reentrenar. El criterio de lectura se fijó antes de correrlo: si el intervalo de B − A seguía enteramente positivo, la conclusión se mantendría.

<!-- cols: 2.0,1.5,1.5,1.5,1.5 -->
| WRMSSE (ensamble TFT) | Validación, 112 días | Validación, 168 días | Prueba, 112 días | Prueba, 168 días |
|---|---:|---:|---:|---:|
| TFT A | 0,7362 | 0,7298 | 0,7068 | 0,6567 |
| TFT B | 0,9391 | 0,8117 | 0,8793 | 0,6983 |
| Brecha B − A | +27,5 % | +11,2 % | +24,4 % | +6,3 % |

![Figura 3. Brecha B − A antes y después de corregir el defecto de predicción, con IC 95 % del bootstrap pareado.](informe_director/figures/fig3_sensibilidad_h25.png "76")

El defecto perjudicaba mucho más a la Config. B, porque sus 40 variables macro, casi constantes en la ventana, quedaban muy lejos de lo visto en entrenamiento al rellenarse con ceros. Explica cerca del 76 % de la brecha en prueba. Aun así, B sigue siendo peor que A, con IC 95 % [+0,036; +0,047]. **El rechazo de H₁ es robusto; la magnitud no lo es.** En el manuscrito, el resultado principal (+24,4 %) irá acompañado de este análisis de robustez (+6,3 %). El código ya está corregido.

### 4.4 Reconciliación jerárquica

Se compararon seis estrategias que hacen coherente el pronóstico entre niveles (el total debe ser la suma de sus partes): base, bottom-up, dos variantes de top-down, MinT-OLS y MinT-WLS. En los 12.350 nodos agregados se usaron pronósticos AutoETS comunes a A y B, para que la diferencia entre configuraciones entre solo por el nivel producto-tienda. La estrategia de cada modelo se eligió en validación, y la prueba se evaluó una sola vez.

![Figura 4. WRMSSE en prueba 2016 por modelo y estrategia de reconciliación (en negrita, la mejor de cada modelo).](informe_director/figures/fig4_reconciliacion_test.png "86")

- **Bottom-up es la mejor estrategia** para LightGBM A, LightGBM B y TFT A. Los pronósticos AutoETS de los agregados son peores que la suma de un buen modelo de ML entrenado en el nivel producto-tienda.
- **MinT-WLS** es la mejor estrategia no trivial y la única que mejora el nivel de producto, en torno a un 3 %.
- **TFT B es el único caso en que reconciliar ayuda** (−14,6 % frente a su bottom-up), porque su suma es mala justamente en los agregados. Aun así, sigue siendo peor que TFT A.
- La reconciliación iguala a A y B solo porque reemplaza los agregados de ambos por los mismos; **no corrige el efecto de la macro**.

### 4.5 Qué indicadores aportan

Con 48 meses efectivos de datos, solo 2 de los 20 indicadores superan la prueba de significancia de información mutua: el crédito al consumo (`TOTALSL`) y la tasa de desempleo (`UNRATE`). En LightGBM B, las 40 columnas macro suman apenas el 3,2 % de la importancia SHAP, y la primera aparece en el puesto 21. La versión curada (Config. C) tampoco mejora: es significativamente peor que A en validación (+2,4 %). Una fuente macro adicional, las ventas minoristas del US Census Bureau, tampoco aportó información sobre FRED. A frecuencia diaria y nivel producto-tienda, la señal macro nacional y mensual es débil frente a la historia de la serie, el calendario y el precio.

## 5. Contribuciones

1. **Un resultado negativo riguroso** sobre el valor de la macro FRED en el pronóstico jerárquico del M5, consistente en dos periodos, dos familias de modelos y una replicación independiente.
2. **Un protocolo de prevención de fuga en tres capas** para variables exógenas en pronóstico a horizonte. Distingue entre una variable que no mira el futuro y una variable que realmente está disponible en el momento de pronosticar.
3. **Un framework reproducible** de datos a reconciliación: Makefile, versiones exactas, semillas fijas, pruebas automatizadas y un bloqueo que impide reevaluar el conjunto de prueba.
4. **Evidencia metodológica:** un ensayo en un subconjunto puede invertir el signo del resultado completo, y un defecto silencioso de predicción puede multiplicar por cuatro una brecha entre modelos.

## 6. Limitaciones principales

- **Datos:** la prueba cubre 143 días, porque los últimos 28 días del M5 no son públicos; por eso no hay comparabilidad directa con la tabla de la competencia. La selección de la macro se basa en solo 48 meses efectivos.
- **Modelos:** se evaluó una sola arquitectura de deep learning. La optimización de hiperparámetros se hizo sobre un subconjunto y solo con la Config. A, y el óptimo quedó en el borde del espacio de búsqueda. No se incluyeron modelos especializados en demanda intermitente, aunque el 78 % de las series lo es.
- **Evaluación:** el bootstrap trata las series de cada nivel como independientes, por lo que los intervalos son algo optimistas. Los niveles agregados tienen de 1 a 3 series.
- **Reconciliación:** los pronósticos de los agregados son solo AutoETS; con modelos de ML en esos niveles el resultado podría diferir.
- **Mecanismo:** el desplazamiento de la macro está documentado, pero no explica por sí solo el daño.
- **Alcance:** no se evalúa el despliegue del modelo en producción; queda como trabajo futuro.

## 7. Próximos pasos

Con la fase experimental cerrada, comienzo la redacción del manuscrito. Los resultados de este informe son definitivos: el conjunto de prueba no se volverá a evaluar. Tras la redacción vendrán la revisión final, la reproducción completa desde cero y la preparación de la defensa.

<!-- cols: 2.2,5.0 -->
| Capítulo | Contenido |
|---|---|
| Metodología | Datos, prevención de fuga, configuraciones, modelos, métrica, protocolo de evaluación y reconciliación |
| Resultados | Prueba de H₁, análisis por nivel, robustez, reconciliación e importancia de los indicadores |
| Discusión | Interpretación del resultado negativo, mecanismo abierto, limitaciones y trabajo futuro |

## Material de respaldo

- **Repositorio:** https://github.com/FerF17/mad_disertacion (código, resultados y documentación).
- **Notebooks ejecutados con salidas guardadas:** `08_final_results` (resultados oficiales sobre el M5 completo, con las tablas y figuras de este informe) y `04b_baseline_full_results` (modelos de referencia sobre el M5 completo).

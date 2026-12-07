# Decisiones D1–D9

Evidencia: corrida real `auto-bde95c04df4aa4894f91` (muestra 10%, Docker/Airflow/MLflow, solo CPU). Resultados completos en `docs/resultados_corrida_10pct.md` y en `data/output/runs/auto-bde95c04df4aa4894f91/`.
Las pruebas sintéticas verifican comportamiento, no rendimiento del caso financiero.

| Decisión | Elección y justificación | Alternativa y compromiso | Evidencia (corrida real 10%) |
|---|---|---|---|
| D1 | Decay relativo 100*(ref-observado)/ref. Train→holdout para sobreajuste; holdout→ola para degradación temporal. Opción absoluta en puntos de AUC, umbrales en esa misma unidad. | No mezclar tipos ni referencias. Alerta de desempeño no prueba por sí sola data drift. | catb decay 1.80%; random_forest 15.13% y extra_trees 16.21% descartados (>10%); ridge −0.11%. Backtesting de catb sin alerta. |
| D2 | CPU portable por defecto; GPU opt-in con prueba real por backend y fallback. Modo sequential/parallel/benchmark configurable; un hilo por estimador. | Benchmark duplica entrenamiento y mide overhead; modo único reduce costo. Workers limitados por CPU, RAM requiere elección manual. | Modo parallel, 2 workers, solo CPU (16 hilos lógicos, sin GPU): entrenamiento final 401 s. Sin speed-up medido (no se corrió benchmark). |
| D3 | Una tarea por HPO de modelo; etapas compartidas para preparación, entrenamiento, backtesting y reporte. | Reintentar HPO no repite otros modelos; un fallo durante entrenamiento puede repetir el lote si aún no escribió el checkpoint. | 17 tareas: 9 HPO en paralelo y 8 etapas generales (captura en `docs/img/airflow_graph.png`). |
| D4 | Captura de positivos en top 10%, con lift y precisión complementarios. Capacidad de contacto es supuesto configurable. | Evita inventar márgenes/costos económicos; empates estables dependen del orden de filas, documentado. Scores no requieren calibración. | catb: captura top-10% 0.5257, lift 5.26, precisión 17.2% (tasa base ≈3.3%). Sin afirmar causalidad de campaña. |
| D5 | Optuna TPE, CV estratificada sobre entrenamiento; transformaciones dentro del Pipeline. GridSearch queda disponible. Presupuesto por trials/tiempo. | Mantiene P2; no es CV temporal ni anidada. Timeout modifica cantidad de trials y GPU no es bit a bit determinista. | 15 trials y 600 s por búsqueda. catb: 15 trials, 383.6 s, AUC CV 0.8515. gradient_boosting_sklearn solo 2 trials y adaboost 7 por el tiempo límite. |
| D6 | MLflow HTTP en contenedor, SQLite persistente y artefactos servidos; PostgreSQL separado para Airflow. Cliente/servidor MLflow 3.1.0. | SQLite adecuado para el pequeño grupo con concurrencia controlada; PostgreSQL sería preferible con muchos escritores. Versiones fijadas a la prueba, no afirmación de ser las más recientes. | Runs y tags en MLflow (capturas en `docs/img/mlflow_*.png`); imágenes construidas y ejecutadas en Docker Desktop. |
| D7 | Identidad por config/datos/commit/código efectivo/imagen; reusar runs sin eliminar, locks y marcadores. Etiqueta manual incompatible se rechaza. | Hash exacto implica I/O adicional. Filesystem local compartido; no promete exclusión distribuida. Artefactos completos se reutilizan, un reintento reanuda incompletos. | Dos ejecuciones del DAG con la misma configuración (`auto-bde95c04df4aa4894f91`): la repetición duró 3:14 frente a 1:39:40, reutilizó las etapas (`_SUCCESS.json`), no creó clave ni carpeta nuevas y añade un tag `airflow_attempt.*` en lugar de un run nuevo (`docs/evidencia_idempotencia.md`). |
| D8 | Filtros AUC/decay, luego captura top-k; empate práctico→AUC→tiempo→nombre. Selección solo en holdout p1–p6; todos los candidatos se evalúan después en p7–p10. | Se cambia P2 que incorporaba BT en selección para preservar evaluación temporal posterior. Sin candidato se reporta null y no se promueve. | Campeón catb (captura 0.5257); lgbm en empate práctico (0.5213). Versión 1 con alias `champion` (`promotion.json`, `champion.json`). |
| D9 | Producción: mensual tras llegada de datos/etiquetas suficientes; revisar degradación para decidir anticipar una corrida. Parcial manual schedule=null. | No implementar triggers automáticos; frecuencia debe contrastarse con desempeño real y demora de etiquetas. | Backtesting p7–p10 de catb: AUC 0.829–0.854 y captura 0.450–0.526 frente a 0.8554 y 0.5257 en holdout; sin alerta de decay. |

## Promoción

Versión idempotente con tag `version_key` en su creación; fuente es el run del modelo FINAL, no HPO.
Un candidato reemplaza al campeón si supera `registry.min_margin` en la métrica primaria, sobre una
misma identidad de evaluación (datos, semilla, split, muestra y definición de negocio). Si cambia el
conjunto evaluado, queda challenger y exige reevaluar ambos antes de promover; comparar números de
conjuntos distintos no es evidencia suficiente. Sin campeón previo se promueve el primer candidato válido.
Errores del servidor se propagan; no se interpretan como ausencia de campeón. Bloqueo local compartido.

## Monitoreo y honestidad de medición

CPU/RAM = proceso y descendientes. Conservar objetos Process evita reinicializar contadores de hijos.
Porcentaje CPU puede superar 100% al utilizar varios núcleos; `cpu_cores_equiv_avg/max` expresa núcleos
lógicos equivalentes de utilización, no identidad de núcleos físicos. `cpu_cores_logical` es capacidad;
`estimator_threads=1` es el límite configurado. GPU = dispositivo global y puede incluir otros procesos.
`execution_device` proviene del backend verificado; disponibilidad GPU no implica uso en una tarea CPU.
Muestreo puede omitir picos entre intervalos; RSS agregado puede contar páginas compartidas más de una vez.
Reporte incluye su propia fase de armado; excluye su subida final de logs y escritura del marcador.

## Cambios preservados

Nueve modelos, semilla, división 6/4, muestreo estratificado, pipelines de preprocesamiento, Optuna,
validación de fechas, ROC, Docker y alias. El entrenamiento normal no compara secuencial/paralelo salvo
modo benchmark. La ejecución local mediante main.py y el DAG de Airflow comparten las etapas centralizadas en src/stages.py. Se retiraron main_p2.py y la opción --legacy para eliminar rutas redundantes, sin modificar los algoritmos de entrenamiento ni el registro de modelos.

## Posprocesamiento de la inferencia (P3, Sección 5)

La regla del enunciado se implementa con dos ajustes en `src/posprocessing.py`:

- **Monto nulo o negativo cuenta como 0** (`log(monto + 1) = 0`). Con un monto nulo la puntuación sale nula y no se puede asignar grupo. Alternativa descartada: excluir al cliente, que dejaría clientes sin puntuar.
- **Los grupos se asignan sobre el ranking de la puntuación** (`rank(method='first')` y luego `qcut` con `dist_ge`). Muchos clientes empatan en puntuaciones bajas y `qcut` directo falla con cortes repetidos. Se mantienen las proporciones del enunciado (5 % en el grupo 1, 3,5 % en el 10) y los empates se resuelven por orden de aparición. Alternativa descartada: `duplicates='drop'`, que reduciría el número de grupos.

## Decisiones de la Práctica 3 (D10–D14)

Evidencia: reportes `monitoring_report.json` de p7–p10 (`docs/evidencias/monitoreo_p3/reports/`), gráficos en `docs/img/psi_*.png` y resultados de backtesting del parcial.

| Decisión | Elección y justificación | Alternativas descartadas | Evidencia |
|---|---|---|---|
| D10 Referencia | **p6 completo** (`p6_extrac.csv`, 236 914 filas, sin target). Es el último mes del bloque p1–p6 con el que se entrenó y seleccionó el campeón (D8: selección solo en p1–p6, evaluación en p7–p10). Es el mes más cercano a producción y no cambia, así todos los meses se miden contra lo mismo y p7 tiene un "mes previo" real para la matriz de transición. | (1) Distribución completa de entrenamiento/test: el campeón se entrenó con una muestra estratificada del 10 % (D4/D5), esa muestra no representa el volumen real que llega cada mes. (3) Ventana móvil: la referencia se movería con la deriva y ocultaría el drift gradual. Limitaciones: un solo mes no captura estacionalidad, y p6 incluye clientes usados para entrenar, por lo que el score de referencia es en parte dentro de muestra. | `monitoring.reference_files` en `config.yaml`; cortes guardados en `output/inference/referencia_cortes.json` (artefacto de MLflow en cada run de monitoreo). |
| D11 Arquitectura | **Centralizado**: `dags/monitoring_dag.py` separado, lo dispara la última tarea de la inferencia (`disparar_monitoreo`, sin esperar el resultado) con `mes`, `key` e `inference_run_id`; también se puede lanzar a mano con `--conf '{"mes":"p7"}'`. Si el monitoreo falla, **no se bloquea la entrega**: los scores, el TLV y los grupos ya están guardados y registrados antes de monitorear. Un mes sin monitoreo se reintenta (retries en config) sin repetir la inferencia. | Integrado en el DAG de inferencia: menos código y un solo disparo, pero un error del monitoreo detendría o ensuciaría la entrega, y cada modelo nuevo arrastraría su monitoreo en el mismo DAG. Se escogió separar por el costo de escalar a más modelos y por gestión del cambio (umbrales y métricas se cambian sin tocar la inferencia). | La inferencia termina en `registrar_inferencia`; el monitoreo escribe `monitoring_run_id` en el run de inferencia y `inference_run_id` en el suyo. |
| D12 Umbrales y semáforo | PSI y KL: moderado ≥ 0.10, alto ≥ 0.25 (convención habitual de PSI). Volumen: desviación respecto de la referencia ≥ 25 % moderado, ≥ 50 % alto. Compute logs ausentes = moderado. Semáforo por dimensión (datos, calidad predictiva, tecnológica) y estado general = el más severo. Plan de acción por nivel en `monitoring.plan_accion`: estable = continuar; moderado = revisar variables y entregar con nota; alto = entregar marcado "en revisión" e investigar origen. Ninguna alerta reentrena (S13). La matriz de transición se reporta sin umbral porque no hay base histórica para calibrarlo. | Umbrales por variable: sin histórico para calibrar. Bloquear la entrega en alerta alta: descartado por D11. | `monitoring.psi/kl/volume_deviation/plan_accion` en `config.yaml`. |
| D13 Construcción de métricas | Variables numéricas: 10 cortes por cuantiles de la referencia (cortes únicos) + un intervalo propio para nulos. Categóricas: 20 categorías más frecuentes + `OTHER` + `MISSING`. Valores imputados/centinela repetidos colapsan en un solo intervalo (cortes únicos) y se miden como cualquier valor. Score: 10 deciles de la referencia. Grupos de ejecución: se cuentan con los **cortes TLV fijos de la referencia** (no con el ranking del mes, que siempre da 5 %/3,5 %…, y haría el PSI de grupos siempre 0). Epsilon 1e-6 para evitar log(0). | Más cortes: inestables con meses pequeños. Cortes recalculados cada mes: no comparables. | `bins`, `max_categories`, `score_bins`, `epsilon` en `config.yaml`; perfiles en `referencia_cortes.json`. |
| D14 Periodicidad | Monitoreo **mensual**, en cada llegada de datos, igual que la inferencia y el entrenamiento mensual de D9. Un entrenamiento anticipado (D9) solo se evaluaría si hay alerta alta sostenida en dos meses y degradación en el backtesting. | Semanal/diario: los datos llegan por mes y el target tarda en llegar; más ruido sin más información. | `schedule=None` en ambos DAGs; un trigger de inferencia por mes, que dispara el monitoreo. |

### Cambios respecto del parcial

Ninguno sobre el campeón (misma versión 1, alias `champion`, sin reentrenar ni tocar el preprocesamiento). Se agregan módulos nuevos; `src/monitoring.py` del parcial se reutiliza para CPU/RAM. Los dos ajustes del posprocesamiento (ver arriba) son de la P3.

### Ampliación de D11–D13 (preliminar)

- **D12, calidad predictiva:** los deciles del score se clasifican con los mismos cortes de PSI/KL y cuentan para el semáforo.
- **D12, tecnológica:** tiempo total y RAM máxima frente a la línea base (primer mes): moderado desde 1.5 veces, alto desde 2. CPU (núcleos usados / disponibles): 0.70 y 0.90. Rango de fechas: alto si el archivo trae más de un periodo o ninguno. Valores iniciales sin histórico. La línea base queda en `linea_base_tecnica.json`; si la primera corrida fue anómala, borrarla y repetir p7.
- **D12, plan de acción:** `docs/plan_de_accion.md` (preliminar).
- **D12, KS (extra):** estadístico D, moderado desde 0.05 y alto desde 0.10, informativo. No se usa el p-valor porque con cientos de miles de filas casi cualquier diferencia es significativa. KS no considera nulos; PSI sí.
- **D13, etapas (extra):** se calcula PSI en las entradas y en las columnas preprocesadas; las discretas y dummies como categorías, y por variable se toma el máximo. Informativo.
- **D13, limitación:** una variable de entrada muy concentrada en un valor puede quedar sin cortes por cuantiles y el PSI solo detectaría cambios en nulos. `scripts/resumen_monitoreo.py` las lista para revisarlas.

### Explicabilidad en el monitoreo (SHAP)

Sugerencia del docente. El PSI indica cuánto cambió una variable, no cuánto le importa al modelo. Por eso el monitoreo calcula la media de |SHAP| por variable (TreeSHAP nativo de CatBoost) en la referencia y en el mes, sobre una muestra de 5 000 clientes con semilla fija, y marca como prioritarias las variables en alerta que están entre las 10 más importantes. Las dummies de una variable categórica se suman por cliente. Además se pondera el drift por contribución: peso_i = |SHAP_i| / suma de |SHAP| (referencia, fija todos los meses) y PSI ponderado = suma de peso_i × PSI_i; el ranking por peso_i × PSI_i indica qué revisar primero. El PSI ponderado se clasifica con los mismos cortes 0.10/0.25 como referencia orientativa, no calibrada para un promedio. Por ahora es informativo y no cambia el semáforo: un promedio puede diluir un cambio fuerte en una variable de poco peso. Limitaciones: SHAP explica el modelo, no prueba causalidad ni caída de desempeño; se mide sobre una muestra y en log-odds. Configuración: `monitoring.shap`.

### Variables de negocio dentro del campeón

La Sección 5 de la guía indica que `monto`, `prob_value_contact` y `grp_campecs06m` no entran al modelo. En el campeón del parcial, `prob_value_contact` está excluida (`cols_excluir`), pero `monto` y `grp_campecs06m` sí son predictores. Se mantiene así porque la P3 exige usar el mismo campeón sin reentrenar. Implicancia: ambas influyen dos veces en el TLV (en `prob` y en el posprocesamiento) y su drift afecta tanto al score como a los grupos. Corregirlo requiere reentrenar, fuera del alcance de la P3.

### Respuestas de la simulación p7–p10 (Sección 9)

Ver README. En resumen: la población empieza a moverse en p7 (`senthtml_1m`, `ctd_camptototrcnl06m`, PSI moderado), supera el umbral alto en p8 (`ctd_sms_received`) y se agrava en p9–p10 (`ctd_camptototrcnl06m`, `senthtml_1m`, `grp_campecs06m`), mientras el PSI del score se mantiene estable (< 0.04) y la calidad predictiva no alerta. La dimensión tecnológica solo alerta (moderado) en p10, por volumen (+34 % frente a la referencia).


# Práctica 4: cartera

## Modelo fuga

Predice `cancela_3m` (cancelar todo el préstamo en los primeros 3 meses). Su probabilidad entra en la ganancia esperada como `(1 - P(cancela))`. Detalle y evidencia: `docs/fuga_decisiones.md`.

### Datos y limpieza (D15)

- **Unión:** `pN_extrac` + `pN_data_extra` + `pN_targets_extra` por `key_value` y `partition`, con el código común (`src/cartera/comun/datos.py`).
- **Filas:** solo compradores (`target = 1`) con `cancela_3m` conocido.
- **Fuera por regla:** identificadores, fechas técnicas, targets, información futura (`monto_aceptado`, `copamiento` y demás de `targets_extra`) y las duplicadas de `cartera_entrenamiento.duplicadas_descartar`. Quedan 84 variables.
- **Selección con SHAP:** SHAP en p4-p6 con los cortes con rezago. Regla fijada antes de comparar: el grupo más pequeño cuyo AUC no baje más de 0.005. Con 10 variables el AUC fue 0.7749 frente a 0.7724 con 84 (XGBoost).
- **Variables finales:** `urgencia_financiera`, `ssff_mora_ratio`, `tea`, `cre_sldtotfinprm03`, `prm_svprmecs06m`, `mora_reciente_flag`, `fraccion_deuda_ingreso`, `ssff_pressure_index`, `cem_cuota_max`, `monto`.
- **Preprocesamiento (el del parcial):** numéricas con nulos en -9999999 y escalado; categóricas con `SV` y One-Hot, ajustado dentro de cada corte.

### Ventana y rezago (D16)

| Uso | Entrena | Evalúa |
|---|---|---|
| Validación (HPO y elección) | p1; p1-p2; p1-p3 | p4; p5; p6 |
| Modelo final | p1-p6 | - |
| Backtesting | - | p7, p8, p9 |

`cancela_3m` se conoce 3 meses después, por eso para evaluar el mes M se entrena solo hasta M-3. El modelo final usa p1-p6, conocido completo recién en p9: **p9 es la única prueba limpia**; p7 y p8 son de referencia. De p10 en adelante no hay respuesta: se puntúa, pero no se evalúa.

### Cómo funciona el pipeline (DAG `fuga_training_pipeline`)

1. `validate_data`: comprueba MLflow, archivos, columnas y clases.
2. `prepare_data`: guarda los compradores por mes.
3. `hpo` (9 tareas): los 9 algoritmos del parcial con Optuna (hasta 15 trials o 600 s), maximizando el AUC medio de validación. Balanceo con pesos en 7; AdaBoost y Gradient Boosting sin ellos.
4. `select_hpo`: reúne los mejores parámetros.
5. `train`: reentrena los 9 con p1-p6 y mide el tiempo (reemplaza al benchmark del parcial).
6. `get_best_model`: regla del parcial: AUC >= 0.55, decay <= 10 %, mayor métrica de negocio; empate de 0.005 se decide por AUC y luego tiempo.
7. `calibrate`: calibración sigmoide del campeón con sus predicciones de p4-p6.
8. `backtesting`: AUC, probabilidad media frente a tasa real y captura de interés en p7-p9.
9. `register_champion`: registra `cartera-fuga` con alias `champion` y etiquetas de datos y código.
10. `generate_report`: escribe `reports/data/fuga_reporte.md` y el AUC de referencia en `referencia_modelos.json`.

**Métrica de negocio:** interés en riesgo (`monto_aceptado x TEA x plazo / 12`) de quienes cancelan que queda en el 20 % superior, ordenando por probabilidad calibrada x interés. `monto_aceptado` y el plazo se usan solo para evaluar, nunca como variables. El 20 % es un supuesto. La métrica se cambió después de ver la primera corrida (ordenar solo por probabilidad capturaba menos que el azar).

### Resultado (v4)

CatBoost. Validación: AUC 0.7741 y 60.7 % del interés en riesgo. En p9: AUC 0.762, 66.3 % capturado (solo por interés, sin modelo: 51.6 %) y observado/esperado 0.89.

**Limitaciones:** la selección de variables usó los mismos meses de validación y XGBoost; la validación entrena con 1 a 3 meses; el modelo sobrestima levemente; el diccionario no documenta la fórmula de `urgencia_financiera` (28 % del peso SHAP), que se asume disponible al ofertar.

## D15. Limpieza de datos y variables descartadas (Integrante 1)

- **Cohorte y fuga:** el entrenamiento de monto usa filas con `target == 1` y `monto_aceptado > 0`. `target`, `monto_aceptado`, `copamiento` y las demás columnas de `targets_extra` se excluyen de los predictores por ser targets o información futura. También se excluyen identificadores, fechas técnicas, `partition` y `_periodo`.
- **Variables redundantes:** `drop_features` en `config/monto.yaml` replica `cartera_entrenamiento.duplicadas_descartar` en `config/config.yaml`, según los pares con correlación mayor a 0.995 descritos en el diccionario. Se descarta una representación redundante y se conserva la otra. `monto` se mantiene porque está disponible al puntuar y limita la predicción.
- **Imputación y preprocesamiento:** las variables numéricas imputan faltantes con `-9999999`; las categóricas usan `SV` y codificación One-Hot. La imputación y el escalado se ajustan dentro del pipeline de cada fold para evitar fuga entre entrenamiento y validación.
- **Control:** la lista efectiva de predictores se guarda en `monto_adquisicion_metadata.json`. Si se cambia `drop_features`, hay que volver a entrenar y actualizar las métricas y evidencias.

Alternativa descartada: eliminar variables solo con una correlación calculada sobre todo el dataset; la selección sigue los pares del diccionario y se ajusta dentro de la ventana de entrenamiento.

## D16. Ventana temporal y rezago de cada target (Integrante 1)

- **Ventana de monto:** el entrenamiento y HPO usan p1–p6. La validación temporal expansiva evalúa p4, p5 y p6; el modelo final se reajusta con p1–p6. El backtesting reservado usa p7–p12 y no participa en la selección.
- **Rezago del target:** `monto_aceptado` se usa cuando está observado, es positivo y corresponde a una fila con `target == 1`; no tiene el rezago de tres meses de `cancela_3m`, que pertenece al modelo de fuga. Los targets faltantes o no positivos se excluyen, no se imputan.
- **Límite de predicción:** las predicciones se limitan a `[0, monto]` en HPO, backtesting e inferencia, como criterio conservador para no estimar un desembolso superior a la oferta.

Alternativa descartada: seleccionar el campeón con p7–p12; esos meses se reservan como evaluación fuera de tiempo.

## D17. Combinación de modelos en ganancia esperada y grupos (Integrante 2)

- **Ganancia esperada** (fórmula de la guía): P(toma) x monto estimado x (1 - P(cancela en 3 meses)). Limitación: no considera tasa (TEA) ni plazo, por lo que no mide los intereses.
- **Tope del monto:** el monto estimado no supera el monto ofertado, como criterio conservador para no inflar la ganancia esperada. En p1-p6, 2,466 de 59,622 compradores (4.1 %) desembolsaron más que la oferta, como máximo 4.3 % más; se acepta subestimar esos casos. El MAE de backtesting del modelo de monto debe aplicar el mismo tope (por coordinar con el integrante 1). Alternativas descartadas: sin tope; oferta + 5 %.
- **Grupos de ejecución:** percentiles mensuales de la ganancia esperada con las proporciones de la Práctica 3 (grupo 1 = 5 % superior, grupo 10 = 3.5 % inferior). No se optimizaron: no se cuenta con costos ni capacidad de campaña. La ganancia que concentra cada grupo es informativa y no define los cortes. Alternativa descartada: cortes por ganancia acumulada.
- **Calibración de probabilidades (fuga):** se calibra (sigmoide con las predicciones de p4-p6) porque el balanceo inflaba la probabilidad media de alrededor de 12 % real a 39-44 %. Calibrado, aún sobrestima levemente (observado/esperado 0.84 en p7, 0.93 en p8 y 0.89 en p9). No se recalibra con esos meses para no usar la prueba; se vigila con el umbral del runbook. Propensión: se entrenó con clases balanceadas y, sin corregir, predecía unas 10 veces las ventas observadas (observado/esperado 0.08 a 0.15 en p7-p12). **Decisión: corregir en inferencia, sin reentrenar**, deshaciendo el balanceo con la tasa de compra de p1-p6 (3.28 %): p_real = p·π / (p·π + (1−p)·(1−π)). Observado/esperado corregido: 0.98 (p7), 1.51 (p8), 1.09 (p9), 0.88 (p10), 0.86 (p11) y 1.09 (p12); p8 queda en rojo porque la tasa real subió a 4.8 %. El orden por propensión no cambia (mismo AUC), pero sí el orden por ganancia: alrededor de 80 % del top 20 % se mantiene. La idea de corregir surgió al ver p7-p12, aunque el factor usa solo p1-p6. Alternativa descartada: calibración sigmoide (requiere predicciones fuera de muestra) y excluir la calibración del gatillo.

- **Referencia del drift del score:** fija en p4-p6 (oficial: define semáforo, alertas y cortes de buckets). Como información adicional se reporta el PSI frente a los 3 meses anteriores (ventana móvil), que no genera alertas. La referencia fija solo se actualiza cuando se cambia el modelo. Alternativas descartadas: solo p6; solo ventana móvil (un cambio gradual podría pasar desapercibido y la guía pide la referencia de entrenamiento).

- **Importancia para el PSI ponderado y las 5 variables principales:** SHAP en propensión y fuga (campeones CatBoost, continuidad con la P3); permutación en monto, cuyo campeón es Random Forest. El reporte indica el método de cada modelo. Limitación: al usar métodos distintos, las importancias no son comparables entre modelos; solo se usan dentro de cada uno.

- **Umbrales de PSI:** ámbar desde 0.10 y rojo desde 0.25. La guía de la práctica los propone como referencia para el drift del score; se extienden al PSI por variable y al PSI ponderado para mantener un criterio uniforme. Un rojo inicia una revisión y no dispara por sí solo un reentrenamiento. Se reevalúan si generan demasiadas o muy pocas alertas. Alternativa descartada: cortes más estrictos (0.05 / 0.15), sin evidencia que los respalde.

- **Migración entre buckets:** matriz mes anterior vs mes actual (deciles con los mismos cortes de la referencia). El semáforo usa el mayor cambio, frente al mes anterior, en el tamaño de un bucket o en la diagonal: ámbar desde 3 puntos y rojo desde 6 (umbrales de la guía). En p7 no hay diagonal previa y solo se evalúa el cambio de tamaño frente a p6. La matriz incluye a los clientes presentes en ambos meses. Alternativa descartada: comparar contra la referencia, que ya cubre el PSI del score.

- **Tasa de venta por grupo:** la guía la define como ventas sobre leads gestionados. No identificamos en los datos una columna que registre la gestión, por lo que asumimos que todos los clientes puntuados fueron gestionados y se divide entre todos los del grupo. Limitación: si no se contactó a todos, la tasa real sería distinta y podría cambiar el orden entre grupos; con el registro de gestión se corregiría el denominador. Como los grupos se ordenan por ganancia esperada, la alerta de orden se lee junto con la ganancia real por grupo. Umbrales de la guía: ámbar bajo 93 % y rojo bajo 80 %. Alternativa descartada: estimar quién fue contactado con otras columnas, porque no se puede comprobar.

- **Alerta de negocio:** se compara la relación real/esperado del 20 % superior con la de la referencia fija p4-p6. La guía pide alertar una caída sostenida dos meses sin fijar su tamaño; se usa de forma provisional una caída relativa mayor al 10 % (analogía con la tolerancia `max_decay_percent` del proyecto): un mes es ámbar, dos seguidos rojo. La alerta preventiva avisa si la caída crece mes a mes. Limitaciones: la referencia son meses de entrenamiento (puede ser optimista) y el valor real solo existe hasta p9. Alternativas descartadas: caída del 20 %, solo p6 y ventana móvil (se acostumbra a una caída lenta).

- **Alerta preventiva por tendencia (extra):** la guía pide avisar antes de que un indicador cruce el rojo, sin fijar la regla. Se activa si el indicador aún no está en rojo, sus últimos 3 valores empeoran seguidos y, al ritmo promedio, alcanzaría el límite en 2 meses o menos. Tres valores evitan reaccionar a una sola variación; el horizonte de 2 meses deja tiempo para investigar. No dispara reentrenamiento. Limitaciones: proyección lineal, como pronto avisa en p9 y los valores 3 y 2 son criterio de diseño aún no validado. Resultado en p7-p12: de los 2 avisos de p9, uno llegó a rojo (`ctd_sms_received`, en p11) y el otro bajó a verde (`ctd_camptot06m`); los 4 avisos de p11 seguían sin llegar a rojo en p12 y falta p13 para cerrar su horizonte; los 2 de p12 aún no se pueden comprobar. La muestra es muy chica para estimar su acierto. Alternativas descartadas: 2 valores (más falsas alarmas) y 4 valores (avisa tarde).

- **Referencia del drift de variables:** p1-p6, los meses de desarrollo de los modelos, para medir cuánto se aleja la población de la que aprendieron. Es distinta de la referencia del score (p4-p6). Alternativas descartadas: solo p6 (un mes puede ser atípico) y ventana móvil (se acostumbra a un cambio lento).

- **Mínimo de casos para medir desempeño:** 200 filas con resultado; con menos, el indicador queda `sin_dato`. Es un criterio práctico, no validado. En p7-p12 el mes más chico (p11) tiene 76,044 clientes.

- **Relación variable-target:** límite de 30 % (guía). Es una señal sensible: salió en rojo en 12 de 30 evaluaciones de propensión, 19 de 30 de monto y 5 de 15 de fuga. En propensión y monto la mayoría fue por la diferencia y no por cambio de orden (10 de 12 y 16 de 19), sin caída roja de AUC ni de MAE. Por eso sola no activa el gatillo; se mantiene el umbral para no ajustarlo con los meses de prueba.

### Gatillo del challenger (Integrante 2)

- **Regla:** se activa si el indicador principal del modelo está en rojo (caída de AUC en propensión y fuga; MAE en monto) o si hay dos tipos de indicador directo distintos en rojo (varias variables en rojo en variable-target cuentan como uno).
- Un drift de datos o del score sin caída de desempeño no lo activa. Sin target maduro no se activa.
- Activarlo significa entrenar y comparar un candidato; el reemplazo del champion requiere comparación y aprobación.
- **Justificación:** `cancela_3m` llega con tres meses de rezago, y exigir un segundo mes retrasaría más la respuesta. Riesgo: un mes atípico puede activarlo.
- Alternativa descartada: exigir el indicador principal en rojo dos meses seguidos.
- **Resultado en p7-p12:** se activó una sola vez, en propensión en p8 (calibración y variable-target en rojo; la tasa de compra real subió a 4.8 % frente a 3.2 % esperado, y el AUC se mantuvo en 0.845). En p9 volvió a no activarse. Lectura: preparar el candidato y observar, sin reemplazar el champion.

### Runbook de monitoreo (Integrante 2; coordinar con D18)

La guía exige un umbral y una acción por indicador. Los umbrales marcados como "Guía" son de referencia; las acciones, responsables y plazos son propuestas del equipo, aún no validadas.

| Indicador | Umbral ámbar / rojo | Origen del umbral | Acción en ámbar | Acción en rojo | Justificación |
|---|---|---|---|---|---|
| `psi_score` | 0.10 / 0.25 | Guía | Revisar qué variables cambiaron. | Revisar también desempeño y calibración si ya hay resultado; no reentrenar solo por esto. | El cambio de score no prueba que el modelo falle |
| `psi_ponderado` | 0.10 / 0.25 | Propio (extiende el del score) | Revisar las variables que más aportan. | Revisar fuente, nulos y definiciones; si es error de datos, corregir y repetir el mes. | Primero se descarta un problema de datos |
| `psi_variable` | 0.10 / 0.25 | Propio (extiende el del score) | Revisar la variable y vigilarla. | Revisar fuente, nulos y definición; si es error de datos, corregir y repetir el mes. | Primero se descarta un problema de datos |
| `migracion` | 3 / 6 puntos | Guía | Identificar qué buckets cambiaron. | Validar la campaña antes de ejecutarla. | Los cambios afectan a quién se prioriza |
| `caida_auc` | caída de 2 / 5 puntos | Guía | Revisar calibración y variable-target. | Preparar challenger. | El modelo ordena peor |
| `error_mae` | sube 10 % / 25 % | Guía | Revisar el error por tramo de monto. | Preparar challenger de monto. | Estima peor los soles |
| `sesgo_monto` | 5 % / 10 % del monto medio | Propio | Vigilar la dirección del sesgo. | Revisar antes de usar la ganancia. | Un sesgo infla o reduce la ganancia |
| `calibracion` | O/E fuera de 0.9-1.1 / 0.8-1.2 | Guía | Revisar el observado/esperado por decil. | Advertir que la ganancia puede estar sesgada y evaluar corrección. | La ganancia usa las probabilidades |
| `relacion_target` | solo rojo: cambia el orden o difiere más de 30 % | Guía (tramo relevante de 5 % es propio) | - | Analizar el tramo que cambió y confirmar que tenga suficientes casos. | Puede indicar concept drift |
| `orden_grupos` | bajo 93 % / 80 % | Guía | Contrastar con la ganancia real por grupo. | Revisar la priorización antes de la siguiente campaña. | Vender menos no siempre significa valer menos |
| `ganancia_top20` | caída de 10 %: un mes / dos seguidos | Propio (los dos meses son de la guía) | Revisar la selección del 20 % superior. | Escalar al área comercial y revisar la selección. | Una caída sostenida afecta el valor |
| `llegada_datos` | solo rojo: falta un archivo | Propio | - | Escalar al área de datos y no dar el mes por completo. | El análisis quedaría incompleto |
| `duracion` | 1.5x / 2x (provisional) | Propio (factores preliminares de la P3) | Vigilar la siguiente corrida. | Revisar logs y recursos, corregir la causa y volver a medir. | Detecta retrasos; no invalida los resultados |

- **Responsable y plazo:** en ámbar, el responsable del monitoreo antes de la siguiente corrida; en rojo, el responsable de datos o del modelo según la causa, en 2 días hábiles y antes de ejecutar una campaña afectada.
- Las alertas preventivas usan la acción de ámbar.
- **Operación:** el reporte guarda duración, CPU, memoria máxima y reintentos de la inferencia y del monitoreo, además de la duración y reintentos del tablero (se añaden al JSON al terminar). La alerta de duración usa inferencia + monitoreo frente al primer mes que no construyó la referencia; en la corrida que la construye queda `sin_dato`. No incluye la espera ni el arranque de tareas de Airflow. Los factores 1.5 y 2 (provisionales) vienen de la P3 y no están calibrados.
- Un cambio de umbral se anota con valor anterior, nuevo, motivo y evidencia. Los meses usados para ajustarlo no cuentan como comprobación independiente.

### Revisión de umbrales con p7-p12 (Integrante 2)

Análisis de sensibilidad sobre los mismos meses monitoreados; no es una validación independiente. Ningún valor se cambió. Son criterios iniciales, a recalibrar con más meses.

| Criterio | Justificación del valor | Evidencia p7-p12 | Decisión |
|---|---|---|---|
| Sesgo de monto (5 % / 10 % del monto medio) | Analogía con el 10 % que la guía usa para el MAE | Máximo observado 0.75 % | Mantener |
| Alerta de negocio (caída de 10 %) | Misma tolerancia de deterioro del proyecto (`max_decay_percent`) | Peor caída 8.1 % (p7); p8 y p9 subieron. Con 5 % habría alertado por un solo mes | Mantener |
| Mínimo de 200 casos | Protección frente a métricas con muy pocos datos | El mes más chico tiene 76,044 clientes; no influyó | Mantener |
| Tramo relevante (5 %) | Evita alertar por tramos con pocos casos | No se compararon alternativas | Mantener, provisional |
| Duración (1.5x / 2x) | Heredado de la P3; no invalida resultados | p7-p12, inferencia + monitoreo: 26-73 s (base p7: 61 s; máximo 1.2x); inferencia 13-42 s, monitoreo 14-30 s, memoria máxima 2.3 GB, 0 reintentos. La corrida que construye la referencia tarda más (126 s solo el monitoreo en p7) y no se compara | Mantener, provisional |
| Plazos y responsables del runbook | Propuesta del equipo | Sin validación de negocio | Mantener, provisional |

Alerta por tendencia, alternativas (valores seguidos / horizonte en meses):

| Regla | Avisos | Comprobables | Aciertos |
|---|---:|---:|---:|
| 2 / 2 | 18 | 8 | 1 |
| 2 / 3 | 27 | 7 | 2 |
| **3 / 2 (actual)** | 8 | 2 | 1 |
| 4 / 2 | 3 | 0 | 0 |

Se mantiene 3 / 2: con 2 valores hay muchos más avisos y casi todos fallan; con 4 no se puede comprobar ninguno. La muestra no demuestra que sea la mejor. **Limitación:** hubo 23 pasos a rojo entre meses consecutivos y la regla actual no anticipó ninguno (fueron saltos bruscos). Sirve para deterioros graduales, no para cambios repentinos.

**Limitación del gatillo:** variable-target salió en rojo en propensión en p8-p12, así que en esos meses bastaba que la calibración se pusiera en rojo para activarlo. La acción es preparar un candidato, no reemplazar el champion. No se cambia la regla con los meses de prueba; la sensibilidad de variable-target se revisará en el Proyecto Final.

### Estado de los pendientes (Integrante 2)

Cerrados con la corrida real de p7-p12:

- [x] Importancia de variables: SHAP en propensión y fuga, permutación en monto.
- [x] Calibración: fuga con sigmoide y propensión con corrección del balanceo.
- [x] Tope del monto: el modelo de monto aplica 0 <= estimado <= ofertado en su MAE (`src/monto/evaluation.py`).
- [x] Sesgo del monto: en p7-p12 estuvo entre -27 y +142 soles y nunca activó el umbral. Se mantiene.
- [x] Relación variable-target: revisada; es sensible (ver arriba).
- [x] Gatillo del challenger: probado; se activó en p8.
- [x] Referencia del drift de variables (p1-p6) y mínimo de casos (200).
- [x] Datos: propensión usa `pN_extrac`; monto y fuga usan además `data_extra` y targets extra.
- [x] CT del modelo de fuga: diseñado, sin implementar.

Limitaciones que quedan abiertas:

- Alerta de negocio: el umbral de caída de 10 % no se activó en p7-p9 (relación real/esperado 0.94, 1.53 y 1.08 frente a 1.03 de referencia). Tres meses no bastan para validarlo, y la alerta solo mira caídas, no subidas.
- Alerta preventiva: pocos casos comprobables.
- Duración: factores 1.5 y 2 sin calibrar; se mide el tiempo de ejecución del código, no la espera de Airflow.
- Runbook: las acciones, responsables y plazos son propuestas no validadas por un área de negocio.

## D18. Umbrales y acciones del tablero (Integrante 3)

El tablero ejecutivo de monitoreo de cartera tiene como finalidad facilitar el seguimiento del desempeño de los modelos de propensión, monto y fuga, así como evaluar su impacto en los resultados del negocio durante los periodos P7 a P12.

Se establece un enfoque de visualización orientado a la toma de decisiones, priorizando la ganancia esperada, la ganancia real, el porcentaje de cumplimiento, las brechas económicas por grupo de ejecución y las alertas que requieren intervención.

**Criterios de monitoreo y alertas**

Los umbrales se encuentran definidos en la sección `cartera_monitoreo` de `config/config.yaml` y son aplicados por el componente de monitoreo.

Entre los criterios principales se consideran:

- **Deriva de datos y scores:** PSI de 0.10 para alerta ámbar y 0.25 para alerta roja.
- **Desempeño de clasificación:** caída del AUC de 2 puntos para ámbar y 5 puntos para rojo.
- **Desempeño de regresión:** incremento del MAE de 10 % para ámbar y 25 % para rojo.
- **Resultados del negocio:** caída relativa del 10 % durante un mes para ámbar y durante dos meses consecutivos para rojo.
- **Operación:** duración del proceso equivalente a 1.5 veces la referencia para ámbar y 2 veces para rojo.

El tablero consume los archivos JSON mensuales mediante el contrato C3, validando su estructura con `validar_monitoreo()`. Los estados recibidos pueden ser `verde`, `ambar`, `rojo` o `sin_dato`.

**Presentación y acciones**

- **Verde:** indica que el monitoreo no ha identificado una alerta para el indicador. Se mantiene el seguimiento periódico.
- **Ámbar:** requiere revisión preventiva del indicador y de su posible efecto sobre los resultados del negocio.
- **Rojo:** requiere atención prioritaria, análisis de causas y evaluación de las acciones correctivas correspondientes.
- **Sin dato:** identifica información no disponible o insuficiente; requiere verificar su origen antes de interpretar el resultado.

Las acciones específicas son proporcionadas por el componente de monitoreo a través del campo `accion` del contrato C3. El tablero las presenta sin modificar los umbrales ni sustituir las decisiones técnicas del componente productor.

La visualización utiliza una presentación ejecutiva en verde y blanco, priorizando los indicadores de negocio y manteniendo la información técnica detallada como consulta complementaria.

## D19. Problema potencial que anticipa el tablero (Integrante 3)

**Problema identificado: deterioro de los resultados económicos de la cartera asociado a cambios en los datos o en el desempeño de los modelos predictivos.**

Los modelos de propensión, monto y fuga participan en la estimación de oportunidades comerciales y en la priorización de clientes. Sin embargo, los cambios en las características de la población, la distribución de las predicciones o el desempeño de los modelos pueden reducir la efectividad de las decisiones basadas en sus resultados.

Un riesgo relevante es que la ganancia real obtenida resulte inferior a la ganancia esperada, incluso cuando el proceso de inferencia continúe ejecutándose normalmente.

**Mecanismo de detección**

El tablero permite identificar este problema mediante:

- La comparación de la ganancia esperada frente a la ganancia real.
- El seguimiento del porcentaje de cumplimiento y de la brecha económica.
- La identificación de grupos de ejecución con mayores diferencias entre resultados esperados y observados.
- El seguimiento histórico de indicadores de deriva, desempeño y negocio.
- La priorización de alertas rojas y ámbar con sus respectivas acciones recomendadas.

**Impacto potencial en el negocio**

La detección tardía de estas desviaciones podría ocasionar una asignación ineficiente de esfuerzos comerciales, una priorización inadecuada de clientes y una reducción de la rentabilidad esperada de la cartera.

**Acciones de respuesta**

Ante una desviación relevante, se deberá revisar inicialmente los grupos de clientes afectados, contrastar los resultados económicos con los indicadores técnicos y determinar si corresponde ajustar la estrategia comercial, revisar los datos de entrada o evaluar el desempeño de los modelos.

El tablero no ejecuta automáticamente estas medidas, sino que proporciona información para apoyar decisiones oportunas y fundamentadas.

De esta manera, el monitoreo de MLOps se vincula directamente con los objetivos del negocio, permitiendo identificar riesgos antes de que su impacto económico se prolongue durante varios periodos.

## CT del modelo de monto (Integrante 1)

- **Selección técnica:** `GetBestModel()` elige el menor MAE promedio de validación temporal p4–p6; en empate, el menor error absoluto agregado. RMSE se informa como métrica complementaria.
- **Campeón vigente:** Random Forest, con 84 variables predictoras. En validación p4–p6 obtuvo MAE de S/ 1,448.87, RMSE de S/ 2,905.14 y error absoluto agregado medio de S/ 343,581.11.
- **Backtesting OOT:** en p7–p12 obtuvo un MAE ponderado de S/ 1,565.34 sobre 48,544 compradores. Las predicciones se limitan a `[0, monto ofertado]`.
- **Registro y trazabilidad:** `cartera-monto`, versión 1, alias `champion`. La corrida Airflow terminó en `success` con Run ID `manual__2026-12-03T12:23:09+00:00` e imagen Docker `automl-mlops:ff3153e629a6`.
- **Referencia para monitoreo:** `reports/referencia_modelos.json` conserva `fuga.auc` y registra `monto.mae` con el MAE de validación p4–p6: `1448.8704778640897`. El MAE OOT se reporta por separado.

**Plan de reentrenamiento (propuesta, sin implementar):**

| Aspecto | Propuesta | Justificación |
|---|---|---|
| Frecuencia | Monitoreo mensual; reentrenamiento cada 3 meses o antes si se activa el gatillo (D17) | Supuesto alineado con el plan de fuga; no se compararon otras frecuencias |
| Datos | Últimos 6 meses con monto observado, en orden temporal | Mismo tamaño que el entrenamiento actual |
| Reemplazo | MAE al menos 1 % menor en meses no usados para entrenar; si no, se mantiene el champion | En validación, Random Forest y XGBoost difirieron 0.06 % en MAE; el 1 % es un margen provisional |
| Aprobación | Propone el responsable del modelo; aprueba un responsable comercial o de riesgos (rol propuesto) | Separa a quien entrena de quien decide |
| Marcha atrás | Volver el alias `champion` a la versión anterior | Recupera el modelo previo si el nuevo falla |

## CT del modelo de fuga (Integrante 2)

Diseño explicado, **sin implementar**.

| Aspecto | Decisión | Justificación | Alternativa descartada |
|---|---|---|---|
| Ventana de datos | Móvil: últimos 6 meses con `cancela_3m` conocido (con datos hasta p12: p4-p9) | Mismo tamaño que el entrenamiento actual y prevención ante cambios de comportamiento. En p7-p9 no se observó degradación: en cada reentrenamiento se compara con una ventana creciente en la validación con rezago y se conserva la mejor | Ventana creciente como opción fija |
| Frecuencia | Monitoreo mensual; reentrenamiento cada 3 meses, o antes si se activa el gatillo del challenger (D17) | Supuesto de diseño, coherente con los 3 meses de rezago de `cancela_3m` (no se compararon otras frecuencias); el desempeño se mantuvo sin caídas en rojo y el gatillo cubre los cambios entre reentrenamientos | Mensual (cambia poco cada vez); semestral (corrige tarde un deterioro lento) |
| Variables | Se mantiene la lista fija del champion (hoy 10). SHAP se repite desde todas las variables válidas, con la regla de 0.005 de AUC, solo si el reentrenamiento es por gatillo y, como respaldo, una vez al año; se hace antes de comparar el candidato | Las entradas cambian por una señal de deterioro y no por ruido. La revisión anual cubre cambios lentos (supuesto no probado) | Repetir SHAP en cada reentrenamiento; nunca repetirlo |
| Rezago | Solo entran meses con respuesta conocida. Para validar el mes M se entrena hasta M-3 (con p4-p9: p4→p7, p4-p5→p8, p4-p6→p9) | La guía exige respetar el rezago | Validar sin hueco (fuga temporal) |
| Comparación con el champion | El candidato se entrena en el mes t y puntúa en paralelo, sin usarse. Se comparan en t+3, cuando madura el mes t | Ninguno vio esa respuesta | Apartar el último mes maduro (no respeta el hueco) |
| Aprobación | El responsable del modelo propone y un responsable comercial o de riesgos (rol propuesto) aprueba; el alias `champion` se cambia a mano | Separa quién entrena de quién decide | Una sola persona; cambio automático |

**Criterio de reemplazo:** el candidato reemplaza al champion solo si (1) su AUC es al menos 0.55, (2) captura más de 0.005 adicional de interés en riesgo en el top 20 % y (3) su observado/esperado no está en rojo (fuera de 0.8-1.2). En empate se queda el champion. Los valores reutilizan criterios existentes: 0.55 y 0.005 son el AUC mínimo y la tolerancia de empate del proyecto (`min_auc_test`, `tie_tolerance`), y 0.8-1.2 es el rojo de calibración de la guía.

**Registro y marcha atrás:** se anota versión anterior y nueva, métricas, quién aprobó y cuándo. Para revertir, se devuelve el alias a la versión anterior.

**Para implementarlo (Proyecto Final):** el candidato debe registrarse como `challenger`; hoy el pipeline asigna `champion` automáticamente al terminar.

**Limitaciones:** la comparación usa un solo mes y la decisión tarda 3 meses; mientras tanto, un champion deteriorado sigue en uso y el reporte debe advertirlo. La frecuencia y el criterio no se han probado.

## CT del modelo de propensión (Integrante 3)

### Objetivo

Establecer un procedimiento de entrenamiento continuo (Continuous Training, CT) para el modelo de propensión, orientado a mantener su capacidad de identificar clientes con mayor probabilidad de aceptar una oferta crediticia y contribuir a la generación de valor de la cartera.

El reentrenamiento no se realizará automáticamente ante cualquier alerta. Primero se evaluará si el deterioro identificado corresponde a cambios en los datos, disminución del desempeño predictivo o modificaciones en las condiciones del negocio.

### Datos y ventana de entrenamiento

Se propone utilizar información histórica de clientes y ofertas crediticias, considerando las variables predictoras definidas en el pipeline de la Práctica 3 y la variable objetivo correspondiente a la aceptación de la oferta.

El conjunto de entrenamiento se actualizará únicamente con registros cuya respuesta real ya se encuentre disponible, evitando incorporar observaciones con etiquetas pendientes.

Como punto de partida se conservará la configuración y el procedimiento de preparación de datos del pipeline anterior. La amplitud de la ventana de entrenamiento deberá validarse de acuerdo con la disponibilidad de información histórica y la evolución de la cartera.

### Frecuencia y condiciones de activación

Se propone realizar una evaluación mensual del estado del modelo, utilizando los reportes de monitoreo generados para los periodos P7 a P12.

Se considerará la revisión de un posible reentrenamiento cuando se presente alguna de las siguientes situaciones:

- Deterioro sostenido del desempeño predictivo respecto de la referencia.
- Alertas relevantes de deriva de datos o de scores.
- Pérdida de capacidad para ordenar correctamente a los clientes según su propensión.
- Disminución persistente de la ganancia obtenida en los grupos de mayor prioridad comercial.

Los umbrales de alerta se tomarán de `config/config.yaml`. Las señales de monitoreo activarán una evaluación técnica, no el reemplazo automático del modelo.

### Validación del modelo candidato

Si se determina que corresponde reentrenar, se generará un modelo candidato (*challenger*) utilizando el pipeline establecido, con controles de calidad de datos y procedimientos reproducibles.

El modelo candidato será comparado con el modelo vigente (*champion*) mediante información de validación temporal no utilizada para el entrenamiento.

Se evaluarán métricas de clasificación apropiadas para el desbalance de clases, además de la capacidad de priorizar clientes y su impacto esperado sobre los indicadores del negocio.

La selección no dependerá únicamente de una mejora estadística; también deberá verificarse que el candidato mantenga un comportamiento estable y una priorización comercial adecuada.

### Aprobación y despliegue

Se propone que el responsable técnico del modelo evalúe los resultados del challenger y presente la evidencia de comparación para su revisión conjunta con el equipo MLOps y el responsable del negocio.

La sustitución del champion requerirá aprobación previa, registro de la versión y posibilidad de revertir el cambio si se identifica un deterioro posterior.

La identificación nominal de los responsables de aprobación y los criterios definitivos de promoción deberán acordarse antes de automatizar esta etapa.

### Seguimiento posterior

Después de incorporar una nueva versión se mantendrá el monitoreo de deriva, performance, resultados del negocio y funcionamiento operativo.

El tablero ejecutivo permitirá comparar la evolución de la ganancia esperada y real, identificar grupos prioritarios y comunicar las alertas que requieren intervención.

De esta manera, el CT del modelo de propensión se plantea como un proceso controlado de mejora continua, cuyo objetivo final es preservar la utilidad del modelo para la toma de decisiones comerciales.

**Estado de la decisión:** propuesta de diseño pendiente de validación por el equipo. No representa un proceso de reentrenamiento automático ya implementado.

### Criterio de promoción y aprobación (propuesta, sin implementar)

| Aspecto | Propuesta | Justificación |
|---|---|---|
| Reemplazo | AUC mayor en más de 0.005 en dos meses no usados para entrenar | Cercano al margen de error al 95 % del AUC en P7–P10 y P12 (0.0045 a 0.0055); dos meses evitan decidir por un mes atípico |
| Calibración | Observado/esperado entre 0.8 y 1.2 en esos meses | La ganancia esperada usa la probabilidad |
| Meses con pocos compradores | No concluyentes | En P11 el margen de error sube a 0.0098 |
| Si no cumple | Se mantiene el champion | No se cambia sin mejora demostrada |
| Aprobación | Propone el responsable del modelo; aprueba un responsable comercial o de riesgos (rol propuesto) | Separa a quien entrena de quien decide |
| Marcha atrás | Volver el alias `champion` a la versión anterior | Recupera el modelo previo |

El margen de error se estimó con la aproximación de Hanley–McNeil para un solo modelo; no prueba que dos modelos difieran. Márgenes provisionales. Este criterio completa la identificación de roles y promoción indicada arriba.

## D22. Detección de concept drift con target rezagado (Integrante 2)

**Problema.** El desempeño real solo se mide cuando madura el target. En fuga, `cancela_3m` llega con tres meses de rezago (D16); propensión y monto no tienen rezago propio. Esperar el dato dejaría sin señal al equipo durante ese tiempo.

**Decisión: dos momentos.**

| Momento | Qué se mira | Qué se concluye |
|---|---|---|
| Antes del target | PSI de variables y del score, migración de buckets, relación variable-target en los tramos disponibles, volumen y llegada de datos | Alerta temprana: algo cambió, pero no se confirma pérdida de desempeño |
| Con el target maduro | AUC/Gini, calibración O/E, MAE y sesgo, ganancia real por grupo | Confirma o descarta concept drift y habilita el gatillo del challenger |

**Cruce drift × desempeño.** `diagnostico()` combina ambos momentos en cinco casos: todo en orden, data drift benigno, concept drift, data y concept drift, y `sin_target`. Mientras el target no madura, el caso es `sin_target`: se decide solo con alertas tempranas, sin reentrenar ni activar el challenger (regla del gatillo, D17).

**Caso monto y aviso temprano.** En monto, la relación variable-target estuvo en rojo en 3 de 5 variables en p8 y p9 y en 4 de 5 en p10–p12, mientras el MAE nunca llegó a rojo (ámbar en p8 y p10–p12). Sin aviso, el diagnóstico seguía en "todo en orden" y esa señal no se veía. Se agregó un aviso temprano: relación variable-target en rojo en 3 o más variables durante 2 meses seguidos (`aviso_relacion_target` en `config.yaml`); el diagnóstico pasa a `concept_drift_temprano`, activo en monto desde p9.
- **Solo avisa:** no activa el gatillo, porque sin caída del indicador principal no se justifica entrenar un candidato. La acción es revisar esos tramos y preparar un challenger sin activarlo.

**Límite.** Los valores de 3 variables y 2 meses se fijaron observando los mismos meses p7–p12 en los que se evaluó el aviso; no es una validación independiente. No se puede distinguir si p8–p12 fue un cambio real o un efecto de los cortes de tramos. Son criterios iniciales, a recalibrar con más meses.

**Alternativa descartada.** Activar el challenger directamente con la señal temprana: generaría reentrenamientos por señales que aún no pasaron por el desempeño.

## D24. Decisión de negocio que habilita el tablero y siguiente mejora de la cartera (Integrante 2)

**Usuarios.** El tablero tiene dos usuarios: el responsable comercial y el responsable de operación y monitoreo. Se diseñó desde la decisión hacia el dato (método cangrejo): primero qué decide cada uno, luego qué indicador lo sostiene y, al final, de qué reporte sale.

**Decisiones que habilita.**

1. *¿Usamos los scores de este mes?* (operación): llegada de datos, duración, PSI del score y migración de buckets.
2. *¿A qué grupos contactamos?* (comercial): ganancia esperada, tasa de venta y orden de grupos. En P10, los grupos 1 y 2 reúnen 63.7 % de la ganancia esperada con 13.8 % de los clientes.
3. *¿Es confiable esa ganancia?* (ambos): calibración, error del monto, relación variable-target y diagnóstico cruzado, que esperan al target según su rezago.
4. *¿Se activa el challenger?* (operación): estado del gatillo y de la aprobación, vinculado a D20 y D21.

**Qué no hace.** El tablero no ejecuta acciones ni reentrena: presenta la alerta y la acción propuesta, y la persona responsable decide. La ganancia esperada no considera costos de contacto ni capacidad comercial, y la tasa de venta supone que todos los clientes puntuados fueron gestionados (limitación de D17).

**Umbral de volumen de clientes (implementado).** El nivel operativo incluye el indicador `volumen`: filas del mes frente a una referencia fija, p6 (236,914 filas); ámbar bajo 80 % y rojo bajo 60 %, solo caídas (`config.yaml`, bloque `volumen`). Son valores iniciales de criterio: con p7–p12 solo p11 (76,044 filas, 32 %) sale en rojo y los demás meses están entre 102 % y 134 %, de modo que cualquier corte entre 40 % y 90 % da el mismo resultado. Una corrida técnicamente correcta pero incompleta ya no pasa inadvertida: la acción es no dar el mes por completo hasta que el área de datos confirme la llegada. La referencia móvil (promedio de hasta 3 meses previos) se guarda como contexto, sin semáforo, para ver si el cambio es reciente o acumulado.

**Mejora pendiente: subidas.** No se alertan las subidas. En p10 (134 %) no hubo claves ni clientes repetidos y el tipo de documento fue el mismo, así que el aumento fue legítimo y un umbral solo por volumen habría dado una falsa alarma. Una alerta útil sería por duplicados o por cambio de fuente, a coordinar con la validación de datos de entrada (integrante 3).

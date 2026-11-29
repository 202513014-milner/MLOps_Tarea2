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

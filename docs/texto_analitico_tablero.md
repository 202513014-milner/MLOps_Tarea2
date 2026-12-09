# Texto analítico del tablero de cartera (Integrante 2)

Tablero: `reports/tablero_cartera_vista.html`, generado por la tarea `generar_tablero` del DAG `cartera_monitoring_pipeline` a partir de los `monitoreo_<mes>.json` de P7–P12.

## 1. Usuarios y decisiones (método cangrejo)

El tablero se diseñó al revés: primero la decisión, después el indicador que la sostiene y al final el dato que alimenta ese indicador.

| Usuario | Decisión que toma | Indicador que la sostiene | Dato de origen |
|---|---|---|---|
| Responsable comercial | ¿Ejecuto la campaña del mes y a qué grupos? | Ganancia esperada por grupo, orden de los grupos, valor incremental vs. azar | Scores de propensión y monto (inferencia mensual) |
| Responsable comercial | ¿La selección del modelo sigue generando valor? | Ganancia esperada vs. real, ganancia del top 20 % | Target real cuando madura |
| Responsable de operación y monitoreo | ¿Los datos y scores del mes son confiables? | PSI ponderado, PSI del score, migración de buckets | Variables de entrada y scores del mes |
| Responsable de operación y monitoreo | ¿El modelo perdió capacidad y hay que preparar un challenger? | Caída de AUC/Gini, calibración O/E, MAE, relación variable-target; gatillo D20 | Target rezagado vs. referencia del backtest |
| Responsable de operación y monitoreo | ¿La corrida terminó bien? | Filas, archivos faltantes, duración, RAM, reintentos | Logs de inferencia y monitoreo |

## 2. Cómo leer el tablero

La lectura va de lo general a lo particular (cascadeo):

1. **Resumen**: ganancia esperada vs. real por mes. Responde si la cartera cumple.
2. **Negocio**: grupos de ejecución, orden de los grupos y valor incremental. Responde a quién contactar.
3. **Performance**: Gini/AUC, calibración, MAE y relación variable-target frente al backtest. Solo se calcula cuando el target maduró; antes aparece «sin dato».
4. **Control de ejecución**: data drift y score drift. Es la alerta temprana que no espera al target.
5. **Operativo**: salud de la corrida.
6. **Diagnóstico cruzado**: combina drift y performance para decidir entre vigilar, revisar datos o preparar challenger.

Cada alerta trae su acción (preventiva o prescriptiva), un responsable y un plazo. «Urgente» corresponde a rojo; «Vigilar», a ámbar o a una tendencia que empeora tres meses seguidos.

## 3. Hallazgos P7–P12

**Negocio.** Con target disponible (P7–P9), la ganancia real fue 133.0 M frente a 136.4 M esperados en P7 (97.6 %), 190.6 M frente a 123.9 M en P8 (153.8 %) y 141.2 M frente a 131.5 M en P9 (107.4 %). El top 20 % aporta cerca de tres cuartas partes de la ganancia real y el valor incremental frente a contactar al azar estuvo entre 72 y 105 M por mes. El orden de los grupos se mantiene entre 95.6 % y 97.8 %, por lo que la selección sigue siendo útil. P10–P12 tienen ganancia esperada pero el target aún no madura.

**Volumen.** P11 procesó 76 044 filas frente a 240–317 mil en los demás meses, y su ganancia esperada cae a 49.3 M. Es una señal operativa: antes de interpretar la caída como un problema del modelo, hay que confirmar si la base del mes llegó completa.

**Performance.** Propensión mantiene su capacidad de orden (AUC 0.83–0.86, Gini 0.67–0.72, frente a 0.855 del backtest), pero su calibración fue inestable: O/E de 1.51 en P8 (rojo) y entre 0.86 y 0.88 en P10–P11 (ámbar). Monto muestra un MAE entre 10 % y 15 % por encima del backtest desde P10 (ámbar) y cambios en la relación con el target de variables de deuda (`cre_sldtotfinprm03`, `deuda_ssff_score`, `ssff_pressure_index`). Fuga solo tiene target hasta P9 y su calibración osciló en ámbar.

**Drift.** En P12, `ctd_camptototrcnl06m` (PSI 4.41), `senthtml_1m` (4.23) y `mnt_ptm` (1.06) están en rojo, pero tienen baja importancia en el modelo. El PSI ponderado de propensión subió de 0.011 en P7 a 0.190 en P12 y empeora tres meses seguidos: si sigue así, llegaría a rojo en hasta dos meses. La migración de buckets de monto cayó a 48.5 %, lo que indica que el ranking de clientes por monto cambia más que en propensión (54.2 %).

**Operación.** Todas las corridas terminaron en verde: sin archivos faltantes ni reintentos, entre 26 y 73 segundos y menos de 2.3 GB de RAM.

## 4. Diagnóstico y acciones

- **Propensión**: drift de datos benigno, porque el orden se mantiene. Acción: vigilar el PSI ponderado y revisar las variables de campañas y canal HTML antes de la siguiente corrida; no reentrenar solo por drift.
- **Monto**: el champion se mantiene, pero el MAE en ámbar y la migración en rojo piden revisar el error por tramo de monto y validar la campaña antes de ejecutarla.
- **Fuga**: sin target desde P10. Se decide solo con alertas tempranas, sin reentrenar.
- **Datos**: revisar fuente, nulos y definición de las variables con PSI rojo en un plazo de 2 días hábiles y antes de una campaña afectada.

## 5. Decisión champion/challenger (D20)

D20 (Persona 1) se evalúa cada mes en la tarea `evaluar_gatillo_d20`, entre el monitoreo y el tablero, y guarda `decision_d20_<mes>.json`; el tablero lee ese archivo y muestra la decisión oficial por modelo. El gatillo se activa cuando el indicador principal está en rojo o hay dos indicadores directos distintos en rojo, siempre con target maduro.

| Mes | Propensión | Monto | Fuga |
|---|---|---|---|
| P7 | Seguimiento | Seguimiento | Seguimiento |
| P8 | **Entrenar challenger** (calibración y relación variable-target en rojo) | Seguimiento | Seguimiento |
| P9 | Seguimiento | Seguimiento | Seguimiento |
| P10–P12 | Seguimiento | Seguimiento | Target pendiente |

Solo P8 activa el gatillo, en propensión. Desde P9 la calibración volvió a verde o ámbar y queda una sola señal roja por modelo (relación variable-target), que no alcanza la regla. En monto, esa señal sostenida es justamente el aviso temprano de D22: se vigila y se prepara un candidato, sin activar el entrenamiento. En fuga, D20 no puede decidir desde P10 porque el target aún no madura.

D20 solo decide: no entrena ni reemplaza modelos. La comparación D21 y la promoción requieren aprobación humana, que todavía no está implementada; por eso el tablero muestra la decisión pero no permite promover un modelo.

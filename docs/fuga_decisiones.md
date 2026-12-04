# Modelo de fuga (cancela_3m): decisiones

| # | Decisión | Por qué | Limitación |
|---|---|---|---|
| 1 | Variables: sin identificadores, fechas técnicas, targets, información futura ni las 28 duplicadas de config.yaml (incluye `contactabilidad`; queda `prom_score_acepta_12meses`) | Evitar fuga de información y redundancia; se conserva la columna original | La fórmula de `contactabilidad` no está documentada |
| 2 | Validación temporal creciente con rezago: p1→p4, p1-p2→p5, p1-p3→p6; final p1-p6; backtesting p7-p9 | La guía exige respetar el rezago: para evaluar un mes solo se usan etiquetas ya conocidas en ese mes | La validación entrena con 1 a 3 meses; en el backtesting solo p9 es limpio |
| 3 | Los 9 algoritmos del parcial, mismos espacios de Optuna, 15 trials / 600 s, 100 % de compradores | Mismo pipeline | |
| 4 | Balanceo como en el parcial (7 con pesos; AdaBoost y Gradient Boosting sin ellos) y calibración sigmoide del campeón con predicciones de p4-p6 | La probabilidad entra en `(1 - P(cancela))` | El calibrador se ajusta con modelos de cada corte y se aplica al reentrenado en p1-p6 |
| 5 | Regla de campeón del parcial: AUC >= 0.55, decay <= 10 %, métrica de negocio (interés en riesgo capturado en el top 20 %, ordenando por probabilidad calibrada × interés), empate 0.005 → AUC → tiempo | Coherencia con el parcial | El 20 % es un supuesto (coincide con el corte del monitoreo); se reporta 10 % y 30 % |
| 6 | DAG propio `fuga_training_pipeline`; `train` reemplaza al `benchmark` | El benchmark de cómputo se evaluó en el parcial y no interviene en el criterio de selección | |

## Cambio de la métrica de negocio (decisión 5)

La primera corrida (XGBoost, `cartera-fuga` v1, AUC de validación 0.775) ordenaba solo por probabilidad
de cancelar y capturaba en p7-p9 el 17-18 % del interés en riesgo, menos que el azar (20 %): quienes
tienen más riesgo tienen préstamos con menos interés en juego. Se cambió a ordenar por
probabilidad calibrada × interés, que es como se usaría para retener. El cambio se hizo **después** de
ver esos resultados. La referencia exigente pasa a ser ordenar solo por interés, sin modelo.

## Selección de variables con SHAP (completa la decisión 1)

SHAP (XGBoost, campeón con 84 variables) calculado en los meses de validación p4, p5 y p6, entrenando con
los cortes con rezago. Regla fijada **antes** de comparar: el grupo más pequeño cuyo AUC de validación no
baje más de 0.005 respecto de las 84.

| Variables | AUC | Decay % | Interés capturado top 20% |
|---|---|---|---|
| 10 | 0.7749 | 1.51 | 0.6002 |
| 20 | 0.7733 | 2.43 | 0.5987 |
| 40 | 0.7726 | 3.06 | 0.5951 |
| 81 (sin importancia cero) | 0.7716 | 3.43 | 0.5934 |
| 84 | 0.7724 | 3.36 | 0.5952 |

Se eligen 10: `urgencia_financiera`, `ssff_mora_ratio`, `tea`, `cre_sldtotfinprm03`, `prm_svprmecs06m`,
`mora_reciente_flag`, `fraccion_deuda_ingreso`, `ssff_pressure_index`, `cem_cuota_max`, `monto`.

Limitaciones: ranking y comparación usan los mismos meses (puede ser optimista); se comparó solo con XGBoost
y sus parámetros ajustados con 84 variables; `urgencia_financiera` pesa 28 % y el diccionario no documenta su
fórmula (viene de `data_extra`, se asume disponible al ofertar). Evidencia: `reports/data/fuga_shap.csv` y
`reports/data/fuga_seleccion.csv`.

## Ventana, rezago y nulos

- **Ventana (según la guía):** entrenamiento hasta p6 y evaluación fuera de tiempo en los meses siguientes.
- **Rezago:** `cancela_3m` madura 3 meses después, por eso se evalúa solo en p7-p9 (de p10 en adelante no hay respuesta). En la validación, para evaluar el mes M se entrena solo hasta M-3. Antes se validaba sin ese hueco (p1-p3→p4, p1-p4→p5, p1-p5→p6), lo que era una fuga temporal; se corrigió después de ver las corridas anteriores. El modelo final usa p1-p6, conocido completo recién en p9: p9 es la única prueba limpia y p7-p8 quedan como referencia.
- **Nulos y categóricas:** preprocesamiento del parcial (numéricas: -9999999 y escalado; categóricas: `SV` y one-hot), para mantener el mismo pipeline. No se evaluaron otras imputaciones.

## Resultado final (`cartera-fuga` v4, alias champion)

CatBoost con 10 variables. Validación (p4-p6): AUC 0.7741, decay 2.15 %, interés en riesgo capturado en el
top 20 % 0.6072 (XGBoost 0.6002; la diferencia supera el margen de empate de 0.005). La selección de variables
se hizo con XGBoost.

| Mes | AUC | Captura top 20 % | Solo por interés | Observado/esperado |
|---|---|---|---|---|
| p7 (referencia) | 0.7555 | 0.608 | 0.547 | 0.84 |
| p8 (referencia) | 0.7532 | 0.634 | 0.480 | 0.93 |
| p9 (prueba limpia) | 0.7618 | 0.663 | 0.516 | 0.89 |

**Puntuación de meses sin target:** el campeón puntúa p7-p12 sin usar targets, sin probabilidades nulas o fuera
de [0, 1]; probabilidad media entre 0.120 y 0.132. Se probó sobre todos los clientes de cada mes, mientras que el
modelo se entrena y evalúa solo con compradores, así que esa media no se compara con la tasa de cancelación.
La inferencia y el monitoreo de la cartera completa (p7-p12, con los tres modelos) ya se ejecutaron; ver D17 y `reports/data/monitoreo_<mes>.json`.

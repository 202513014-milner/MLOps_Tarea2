# AutoML — Parcial de orquestación

Continuación de P2. Mantiene nueve modelos,
Optuna/GridSearch, preprocesamiento dentro de CV, Docker/Airflow/MLflow y captura top-k.
**Integrar en el repositorio de P2 conservando `.git`; no crear otro repositorio.**

## Inicio en Windows (16 GB RAM)

1. Abrir Docker Desktop (contenedores Linux/WSL2).
2. Copiar el contenido de esta carpeta a una rama del repositorio P2. Conservar `.git` y los CSV locales.
   Se renombró el DAG antiguo a `dags/training_dag.py`: eliminar `dags/automl_training_dag.py` si quedó de una copia anterior.
3. Colocar `p1_extrac.csv` ... `p10_extrac.csv` en `data/input/`. Dataset del curso:
   https://drive.google.com/drive/folders/1IKpzgvN9g9SxBO-dOGoWHmc_E-worDXU
   No subir los CSV a Git. Se exige `p_fecinformacion` YYYYMMDD y diez meses consecutivos.
4. Desde la carpeta que contiene `docker-compose.yml`:

```powershell
Copy-Item .env.example .env
python scripts/up.py
```

`up.py` registra commit/rama/imagen y ejecuta build/up. Alternativa:

```powershell
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail 80 airflow-init airflow-scheduler mlflow
```

Airflow: http://localhost:8080 (`admin` / `admin`, entorno académico local).
MLflow: http://localhost:5000. PostgreSQL es interno para Airflow; MLflow usa SQLite persistente.
No instalar estas aplicaciones en Windows por separado. La construcción descarga paquetes/imágenes y requiere internet.

## Primera corrida pequeña

En Airflow abrir `automl_training_pipeline` → Trigger DAG with config. Usar los parámetros:

```json
{"config_path":"config/smoke.yaml","run_key":"","force":false}
```

El perfil smoke usa 1% de muestra, 2 trials, ejecución secuencial y CPU. El pool HPO tiene 1 slot
por defecto en `config/config.yaml`. Verificar suficientes positivos para CV. El esquema/nulos/fechas
se validan en los archivos completos; la muestra pequeña reduce entrenamiento, no la lectura inicial.
No usar resultados smoke como métricas finales. Perfil normal: `config/config.yaml` (10%, 15 trials,
600 segundos por búsqueda; un trial en curso puede exceder el timeout). El presupuesto por tiempo
puede producir diferente cantidad de trials entre máquinas.

Para cambiar concurrencia del pool editar `airflow.pool_slots` y ejecutar:

```powershell
docker compose exec airflow-scheduler python scripts/configure_pool.py
```

`parallel.mode`: `sequential`, `parallel` o `benchmark`. Benchmark entrena en ambos modos y conserva
ambos artefactos, runs y recursos; el modelo de modo parallel es el candidato final. Un modo único
no tiene speed-up y lo reporta como null. `parallel.workers: 1` está permitido; `-1` usa CPU disponibles.
Para esta laptop empezar con 1 slot HPO y 1–2 workers, sin aumentar memoria de Docker inicialmente.

## GPU opcional

CPU es el valor inicial portable (`use_gpu: false`). Para probar GPU:

```powershell
python scripts/up.py --gpu
```

Activar además `use_gpu: true` en el perfil usado. La reserva GPU del Compose solo expone el hardware;
los backends se prueban con un fit. Si un backend no funciona, queda en CPU. El HPO se mantiene en CPU.
El tag `execution_device` identifica el dispositivo usado. La telemetría GPU es global del dispositivo,
no consumo exclusivo de un modelo. GPU/Windows/WSL2 aún deben comprobarse en la laptop.

## Ejecución local conservada

En Python compatible (se recomienda 3.11 para igualar la imagen):

```powershell
python -m pip install -r requirements.txt
python main.py --input data/input --config config/smoke.yaml
```

Esto ejecuta el pipeline P3 completo sin Airflow, con las mismas funciones de etapas.
Sin `MLFLOW_TRACKING_URI` utiliza SQLite local bajo `data/mlflow`; si se desea el servidor Docker,
configurar `$env:MLFLOW_TRACKING_URI="http://localhost:5000"`.
La ejecución local utiliza `main.py` como punto de entrada y
`src/stages.py` como implementación centralizada de las etapas,
compartida con el DAG de entrenamiento de Airflow.

Se eliminó la ruta de ejecución heredada de la Práctica 2 (--legacy y main_p2.py) para evitar duplicaciones y mantener una única implementación centralizada del pipeline de entrenamiento.

Se mantienen las funcionalidades de HPO, paralelismo y
backtesting en sus respectivos módulos de `src/`.

Para consultar las etapas individuales disponibles:

```powershell
docker compose exec airflow-webserver python -m src.stages --help
```

## Qué se ejecuta

Validar → preparar → HPO por modelo → consolidar HPO → entrenar/benchmark → seleccionar en holdout
→ evaluar TODOS los artefactos en p7–p10 → registrar/promover → reporte.
XCom contiene solo identificadores. Los datasets/modelos viven en disco compartido/MLflow.
Cada modelo HPO y cada entrenamiento final tiene su run, parámetros, AUC/decay/negocio, modelo, ROC,
backtesting de cuatro olas y cómputo. Los modelos finales no se reentrenan en backtesting.
Si no hay candidato admisible, el pipeline informa `champion: null`, evalúa los candidatos y no promueve.

## Idempotencia (mecanismo y procedimiento)

1. Ejecutar con `run_key` vacío y anotar carpeta `auto-*`, IDs y número de runs en MLflow.
2. Volver a disparar el DAG con idénticos parámetros, datos, código e imagen.
3. Todas las etapas completas se reutilizan. Los IDs y número de runs activos e históricos no cambian;
   se añaden tags de intento Airflow y se conserva el identificador de origen.
4. Una tarea incompleta reanuda el mismo run. No se borran runs previos.
5. Cambiar los datos/config/código/imagen produce otra clave automática y conserva la anterior.
   Si se fuerza una etiqueta manual para una identidad distinta, el programa se detiene: usar otra etiqueta.

`force` no destruye resultados completos: permite intentar de nuevo lo incompleto. Para un nuevo
experimento intencional, usar otra etiqueta manual o cambiar la configuración. Los locks requieren
un filesystem compartido (el volumen local del Compose); un despliegue distribuido requeriría locks externos.
No editar código/CSV durante una corrida; la protección de identidad detiene la ejecución si detecta cambios.
La clave incluye un hash del código efectivo además de Git, para detectar modificaciones sin commit.

## Resultados y evidencia

En `data/output/runs/<clave>/`:
- `results_summary.json`: métricas de los nueve modelos finales, tamaño/hash del MISMO artefacto,
  backtesting, selección, promoción y trazabilidad.
- `compute_logs.json`: recursos por etapa (incluida generate_report), HPO y entrenamiento/modo.
- `report.md`: tablas de modelos, 36 filas de backtesting final y recursos por entrenamiento.
- Subdirectorios por etapa, modelos y datos intermedios. MLflow conserva los artefactos pesados.

Las tablas completas de cada corrida están en `data/output/runs/<clave>/report.md`. Un resumen de la corrida
final y la evidencia de idempotencia están abajo y en `docs/`. Conservar una carpeta de corrida con
sus JSON/tablas/gráficos; `.gitignore` excluye datasets, pickles y bundles MLflow. No publicar credenciales.
Los logs de Airflow, PostgreSQL y MLflow persisten en volúmenes. `docker compose down` los conserva;
**no usar `down -v` si quieren conservar experimentos**.

No se incluyen resultados del curso ni capturas fabricadas. Ver [docs/validacion.md](docs/validacion.md) para
el alcance exacto de las pruebas realizadas y [docs/decisiones_diseno.md](docs/decisiones_diseno.md).

### Corrida final (10 % de muestra, 15 trials) — `auto-bde95c04df4aa4894f91`

Ejecutada con Airflow (`manual__2026-10-24T13:52:05`, 17/17 tareas en éxito, ~1 h 40 min), `config/config.yaml`, CPU,
modo paralelo con 2 workers. Datos: meses p1–p6 para desarrollo (127 229 filas de train y 54 531 de validación tras
muestrear el 10 %) y p7–p10 reservados para backtesting.

**Campeón: `catb`** (versión 1 en MLflow, alias `champion`). Captura top-10 % = 0.5257,
AUC validación = 0.8554, decay = 1.80 %. Backtesting sin reentrenar: 4/4 olas válidas y 0 alertas de drift en los 18 artefactos evaluados.

| Modelo | AUC validación | Decay % | Captura top-10 % | AUC medio backtesting (p7–p10) |
|---|---:|---:|---:|---:|
| xgb | 0.8544 | 1.61 | 0.5173 | 0.8435 |
| lgbm | 0.8554 | 4.02 | 0.5213 | 0.8457 |
| catb ★ | 0.8554 | 1.80 | 0.5257 | 0.8434 |
| logistic_regression | 0.8315 | -0.12 | 0.4760 | 0.8134 |
| random_forest | 0.8462 | 15.13 | 0.5034 | 0.8338 |
| ridge_classifier | 0.8298 | -0.11 | 0.4776 | 0.8119 |
| adaboost | 0.8394 | 0.11 | 0.4961 | 0.8255 |
| gradient_boosting_sklearn | 0.8495 | 5.70 | 0.5067 | 0.8377 |
| extra_trees | 0.8239 | 16.21 | 0.4642 | 0.8090 |

`random_forest` y `extra_trees` quedan fuera de la selección por decay > 10 %. `catb` y `lgbm` son prácticamente equivalentes
(captura a menos de 0.005 y AUC casi idéntico); `catb` gana por desempate de AUC.

Observaciones: (1) el límite de 600 s por búsqueda cortó el HPO de `gradient_boosting_sklearn` (2 trials), `adaboost` (7),
`random_forest` (8) y `extra_trees` (11); (2) la corrida fue solo en modo paralelo, por lo que **no hay speed-up medido**
(T_secuencial y speed-up son `null`); (3) se ejecutó con cambios sin commitear (`git_dirty = true`; el `code_hash` identifica el código efectivo).

Detalle completo (HPO por modelo, 36 filas de backtesting, recursos, trazabilidad): [docs/resultados_corrida_final.md](docs/resultados_corrida_final.md).

![DAG en Airflow](docs/img/airflow_graph.png)
![Ejecución del DAG (17 tareas en éxito)](docs/img/airflow_idempotencia.png)
![Runs de entrenamiento en MLflow con sus tags](docs/img/mlflow_tags.png)
![Tags de trazabilidad del campeón](docs/img/mlflow_run_tags.png)

### Idempotencia

La corrida final (`config/config.yaml`, 10 % de muestra, 15 trials) se ejecutó **dos veces** desde Airflow con los
mismos parámetros efectivos (sin sobrescrituras), datos, código e imagen. Mecanismo: clave de corrida determinista
`auto-<huella>`, `_SUCCESS.json` por etapa, `FileLock` y tag `idempotency_key` en MLflow (D7).

| # | Ejecución (`airflow_dag_run_id`) | Inicio (UTC) | Duración | Resultado |
|---|---|---|---|---|
| 1 | `manual__2026-10-24T13:52:05+00:00` | 13:52:47 | 1:39:40 | Crea `auto-bde95c04df4aa4894f91` y sus runs en MLflow |
| 2 | `manual__2026-10-24T17:13:59+00:00` | 17:14:03 | 3:14 | Reutiliza las etapas; misma clave, sin carpeta nueva |

La repetición no generó ninguna clave nueva ni carpeta nueva en `data/output/runs/`. En MLflow, el filtro
`tags.idempotency_key LIKE 'auto-bde95c04df4aa4894f91%'` devuelve **26 runs** antes y después (sin duplicados).
Por diseño, al reutilizar una etapa se añade a su run un tag `airflow_attempt.*` (`_record_attempt`, `src/stages.py`); este tag no se capturó.
Detalle y limitaciones: [docs/evidencia_idempotencia.md](docs/evidencia_idempotencia.md).

![Airflow: ejecuciones de la corrida final](docs/img/airflow_idempotencia.png)
![MLflow: 26 runs tras la repetición, sin duplicados](docs/img/mlflow_idempotencia.png)


## Inferencia mensual (P3)

El DAG `automl_inference_pipeline` puntúa un mes por ejecución con el campeón registrado (alias `champion`), sin reentrenar.

Detalle de las tareas y de las salidas: [`docs/inferencia_mensual.md`](docs/inferencia_mensual.md).

```bash
docker compose up -d
docker compose exec airflow-scheduler airflow dags trigger automl_inference_pipeline --conf '{"mes": "p7"}'  # luego p8, p9 y p10, en ese orden
```

Entrada: `data/input/<mes>_extrac.csv`. Salida: `data/output/inference/<mes>/<corrida>/` (`scores_clientes.csv` no se sube a git).

### Validación de resultados de inferencia

El pipeline incorpora controles automáticos para verificar que las probabilidades estén entre 0 y 1 y que el TLV cumpla la fórmula de negocio.

Las validaciones se ejecutan durante el posprocesamiento y detienen la generación de resultados si se detectan inconsistencias.

Se ejecutaron 15 pruebas automatizadas, todas satisfactorias, incluyendo una prueba que comprueba el rechazo de un TLV incorrecto.

Documentación y evidencias: [Validación de inferencia P3](docs/VALIDACION_INFERENCIA_P3.md).

### Clientes por grupo de ejecución y mes

Clientes puntuados por grupo (1 = 5 % de mayor puntuación TLV, 10 = 3,5 % de menor puntuación), tomados de `data/output/inference/<mes>/<corrida>/resumen_grupos.csv`. Los cortes `dist_ge` fijan la misma proporción en todos los meses; lo que cambia es el volumen de cada mes.

| Grupo | p7 | p8 | p9 | p10 |
|---|---|---|---|---|
| 1 | 12 234 | 12 037 | 13 188 | 15 869 |
| 2 | 21 530 | 21 184 | 23 210 | 27 930 |
| 3 | 18 350 | 18 054 | 19 782 | 23 803 |
| 4 | 30 094 | 29 609 | 32 441 | 39 037 |
| 5 | 33 030 | 32 498 | 35 607 | 42 846 |
| 6 | 33 274 | 32 739 | 35 870 | 43 163 |
| 7 | 38 168 | 37 553 | 41 145 | 49 511 |
| 8 | 36 700 | 36 108 | 39 563 | 47 607 |
| 9 | 12 722 | 12 518 | 13 715 | 16 503 |
| 10 | 8 564 | 8 426 | 9 232 | 11 109 |
| **Total** | **244 666** | **240 726** | **263 753** | **317 378** |


## Monitoreo mensual (P3)

### Cambios de esta versión

| Cambio | Dónde |
|---|---|
| La inferencia dispara el monitoreo (`disparar_monitoreo`) | `dags/inference_dag.py` |
| Semáforo por dimensión: datos, calidad predictiva (score, deciles, grupos, transición) y tecnológica (tiempo, RAM, CPU, fechas, volumen) | `src/monitoring_p3.py`, `src/monitoring_extras.py` |
| PSI/KL por variable y métricas tecnológicas registrados en MLflow | `src/monitoring_p3.py` |
| SHAP y PSI ponderado por contribución | `src/explicabilidad.py` |
| KS junto al PSI y drift en variables preprocesadas | `src/monitoring_extras.py` |
| Tiempo de `registrar_inferencia` incluido en los compute logs | `src/inference.py` |
| Plan de acción por nivel (preliminar) | `docs/plan_de_accion.md`, `config/config.yaml` |
| Resumen y gráficos de p7–p10 | `scripts/resumen_monitoreo.py`, `scripts/graficos_monitoreo.py` |

El campeón no cambia ni se reentrena. Umbrales en `config/config.yaml` (sección `monitoring`); los de KS y tecnológicos son iniciales, sin histórico para calibrarlos.

### Ejecución

El DAG `automl_monitoring_pipeline` (centralizado, D11) lo dispara automáticamente la inferencia de cada mes y no la bloquea. Mide tres dimensiones contra la referencia p6 (D10): **datos** (PSI/KL por variable), **calidad predictiva sin target** (PSI/KL del score, deciles, grupos de ejecución con cortes TLV de la referencia y matriz de transición de deciles) y **tecnológica** (filas, rango de `p_fecinformacion`, tiempos, CPU y RAM). Cada dimensión tiene su semáforo y plan de acción (D12). Los cortes de la referencia quedan en `data/output/inference/referencia_cortes.json`.

```bash
# El campeón vive en el volumen de MLflow del proyecto Docker donde se entrenó: usar el mismo -p <proyecto> (ver `docker volume ls`).
# El monitoreo se dispara solo. Para repetir un mes a mano:
docker compose exec airflow-scheduler airflow dags trigger automl_monitoring_pipeline --conf '{"mes": "p7"}'
python scripts/resumen_monitoreo.py    # copia los reportes y genera docs/resultados_monitoreo.md
python scripts/graficos_monitoreo.py   # regenera los gráficos de PSI y SHAP
python -m pytest tests/test_inferencia.py tests/test_inferencia_p3.py tests/test_monitoring_p3.py tests/test_data_quality.py
```

Reporte por corrida: `data/output/inference/<mes>/<corrida>/monitoring_report.json`. Los cuatro reportes entregados están en `docs/evidencias/monitoreo_p3/reports/`. Decisiones: [docs/decisiones_diseno.md](docs/decisiones_diseno.md) (D10–D14).

### Explicabilidad (SHAP)

Cada reporte incluye `explicabilidad`: importancia SHAP por variable, las alertas prioritarias (en alerta y entre las 10 más importantes) y el PSI ponderado por contribución (suma de peso SHAP × PSI) con su ranking. No modifica el semáforo.

### Plan de acción, extras y resultados

- Plan de acción (preliminar): [docs/plan_de_accion.md](docs/plan_de_accion.md).
- KS junto al PSI y drift en variables preprocesadas: secciones `ks` y `datos_preprocesados` de cada reporte.
- Resultados de p7–p10: [docs/resultados_monitoreo.md](docs/resultados_monitoreo.md) (se regenera con `python scripts/resumen_monitoreo.py`).

### Simulación p7–p10

Clientes por grupo de ejecución: ver la tabla "Clientes por grupo de ejecución y mes" más arriba.

| Mes | Clientes puntuados | PSI del score | Variables en alerta (alta / moderada) | Estado general |
|---|---:|---:|---|---|
| p7 | 244 666 | 0.0027 | 0 / 2 | moderado |
| p8 | 240 726 | 0.0092 | 1 / 2 | alto |
| p9 | 263 753 | 0.0191 | 3 / 2 | alto |
| p10 | 317 378 | 0.0379 | 3 / 1 | alto |

![PSI del score](docs/img/psi_score_evolucion.png)
![PSI de las variables más inestables](docs/img/psi_variables_inestables.png)

Runs de monitoreo p7–p10 en el experimento `automl-venta-financiera` (filtro `tags.etapa = 'monitoring'`). Conservan su fecha de creación porque el pipeline reutiliza el run de cada corrida; el experimento `-monitoring` es historial de la versión anterior.

![MLflow: runs de monitoreo p7-p10](docs/img/mlflow_evidencia_monitoring.png)

Inferencia: la última tarea dispara el monitoreo.

![Airflow: DAG de inferencia](docs/img/airflow_inferencia_p3.png)

Monitoreo: corridas en éxito.

![Airflow: DAG de monitoreo](docs/img/airflow_monitoreo_p3.png)

**¿En qué mes y variables empieza a moverse la población?** En p7 ya hay movimiento moderado en `senthtml_1m` (PSI 0.127) y `ctd_camptototrcnl06m` (0.123). En p8 aparece la primera alerta alta (`ctd_sms_received`, 0.283). En p9 y p10 el cambio es fuerte: `ctd_camptototrcnl06m` (1.39 y 2.25), `senthtml_1m` (0.45 y 1.95) y `grp_campecs06m` (0.34 y 0.26); en p10 se suma `mnt_ptm` con alerta moderada (0.197). Casi todo apunta a variables de campañas y mensajes recibidos; el score casi no se mueve (PSI máximo 0.038, estable).

**¿El monitoreo anticipa la caída del backtesting?** Solo en parte. En el backtesting del parcial el AUC de catb va de 0.8285 (p7, decay 3.1 %) a 0.8539 (p10) frente a 0.8554 de referencia, sin alerta de decay (umbral 10 %). El mes más bajo es p7, y ahí el monitoreo marca solo drift moderado; en p9–p10 el drift de entradas es alto pero el AUC se recupera. Es decir, el drift de datos no se tradujo en pérdida de desempeño: sirve como señal temprana de cambio de población, no como predictor de AUC. Confirmarlo exige el target (S13).

**Semáforo por dimensión.** Datos: moderado en p7 y alto de p8 a p10. Calidad predictiva: estable los cuatro meses (PSI de grupos de ejecución de 0.002 a 0.096, cerca del umbral 0.10 en p10; la permanencia en el mismo decil baja de 56.6 % a 49.5 %). Tecnológica: estable de p7 a p9 y moderada en p10 porque el volumen supera en 34 % al de la referencia; tiempo y RAM no generan alerta. Resumen completo: [docs/resultados_monitoreo.md](docs/resultados_monitoreo.md).

**SHAP.** El PSI ponderado por contribución sube de 0.005 (p7) a 0.019, 0.062 y 0.078 (p10). Alertas prioritarias: `ctd_sms_received` en p8; `grp_campecs06m`, `ctd_sms_received` y `ctd_camptot06m` en p9; `grp_campecs06m` y `mnt_ptm` en p10. Es informativo y no cambia el semáforo.

![SHAP: importancia y drift](docs/img/shap_importancia_drift.png)

**KS y datos preprocesados (informativos).** Toda variable numérica que alerta por PSI también alerta por KS; KS señala además otras, sobre todo en p9 y p10, con sus umbrales sin calibrar. En las columnas preprocesadas aparecen en p9 `ctd_campecsm01`, `max_campecs06m` y `ctd_camptotm01`, que no alertaban en la entrada.

## Pruebas

```powershell
python tests/test_integracion.py
python tests/test_contratos.py
```

La integración crea datos temporales sintéticos, prueba los nueve modelos, ambos modos, backtesting
sin fit, artefactos, reejecución, registro y protección ante cambios de datos. Requiere dependencias locales
completas o un entorno de pruebas con servidor MLflow. Ver límites de plataforma en docs/validacion.md.

## Git y entrega

Guardar P2 con tag `v2.0-p2`; una rama por contribución, commits reales de cada integrante, PR/merge a main.
Tag `v3.0-parcial` solo después de validar. El repo sigue privado, con acceso docente `manassesmauricio-cloud`.
La entrega es la URL del mismo repo P2, no este ZIP. Este paquete no incluye ni inventa historial Git.

Los notebooks heredados son material de P2; el reporte de P3 se consulta en data/output/runs/<clave>/report.md.

La entrega de la P3 es por push a `main` (último commit antes del sábado 14/11 9:00 a.m.); la URL y el hash se registran en el aula virtual.

## Tarea 4 — Modelo 2: monto de adquisición

El campeón vigente es Random Forest, seleccionado por el menor MAE promedio de validación temporal p4–p6, con 84 variables predictoras. Obtuvo MAE de S/ 1,448.87, RMSE de S/ 2,905.14 y error absoluto agregado medio de S/ 343,581.11. En el backtesting OOT p7–p12 obtuvo un MAE ponderado de S/ 1,565.34 sobre 48,544 compradores. Las predicciones se limitan al intervalo [0, monto ofertado].

- [Documentación y resultados](docs/monto_adquisicion_README.md)
- [Reportes y evidencias de MLflow](docs/evidencias/monto_adquisicion/)

## Modelo fuga

CatBoost calibrado con 10 variables, registrado en MLflow como `cartera-fuga` v4 (alias `champion`). En p9: AUC 0.762 y 66.3 % del interés en riesgo capturado en el 20 % superior.

Desde el Proyecto Final, cada nuevo entrenamiento registra su versión con el alias `challenger` y **no mueve `champion`**: la promoción queda reservada a D21 + aprobación humana.

### Cómo ejecutarlo

1. Colocar en `data/input` los archivos `pN_extrac.csv`, `pN_data_extra.csv` y `pN_targets_extra.csv` de p1 a p9.
2. Levantar los servicios: `docker compose up -d`.
3. En Airflow (http://localhost:8080) lanzar `fuga_training_pipeline`.
   - Sin parámetros: corrida real (15 trials, 100 % de compradores).
   - Prueba rápida: `{"n_trials": 1, "sample_fraction": 0.1}`; registra en `cartera-fuga-prueba`.
4. Revisar `reports/data/fuga_reporte.md` y el modelo en MLflow (http://localhost:5000).

Pruebas: `python -m pytest tests/test_fuga.py tests/test_fuga_training_safety.py tests/test_fuga_cohorte.py`.

### Archivos

| Archivo | Contenido |
|---|---|
| `config/fuga.yaml` | Meses, rezago, HPO, métrica de negocio y las 10 variables |
| `src/fuga/pipeline.py` | Etapas del entrenamiento |
| `src/fuga/modelo.py` | Campeón calibrado (`feature_names_in_`, `predict_proba`) |
| `dags/fuga_training_dag.py` | DAG de Airflow |
| `scripts/fuga_shap.py`, `scripts/fuga_seleccion.py` | Evidencia de la selección de variables |

Para repetir la selección: quitar `variables` de `config/fuga.yaml`, correr el DAG y luego, con `docker compose exec airflow-scheduler`, ejecutar `python scripts/fuga_shap.py` y `python scripts/fuga_seleccion.py`.

Decisiones: `docs/fuga_decisiones.md` y `docs/decisiones_diseno.md`. La inferencia de la cartera completa requiere además los modelos de propensión y monto.

## Práctica 4: inferencia y monitoreo de la cartera

**Inferencia.** Cada mes se puntúa con los tres campeones del Model Registry (`automl-venta-financiera`, `cartera-monto` y `cartera-fuga`, alias `champion`), sin reentrenar. Ganancia esperada = P(toma) × monto estimado × (1 − P(cancela en 3 meses)); sobre ella se arman los 10 grupos de ejecución (D17). Los scores por cliente quedan en `data/output/cartera/<mes>/` y no se suben a Git.

La probabilidad de propensión se corrige en inferencia porque el modelo se entrenó con clases balanceadas (`cartera_inferencia.prevalencia_real`, D17).

**Monitoreo.** Por mes: PSI por variable y ponderado, PSI del score, migración entre buckets, desempeño cuando madura el target, negocio, operación, diagnóstico de concept drift y alerta preventiva por tendencia. Genera `reports/data/monitoreo_<mes>.json` (solo agregados) y al final el tablero `reports/tablero_cartera_final.html`, con las secciones por nivel. GitHub Actions publica el archivo subido a `main` en cada push: https://202513014-milner.github.io/MLOps_Tarea2/. Las métricas de backtesting de referencia están en `reports/referencia_modelos.json`.

**Cómo ejecutarlo** (con `python scripts/up.py` y los CSV p1 a p12 en `data/input`):

1. Tener registrados los tres campeones con alias `champion`. En un entorno nuevo, lanzar en Airflow y esperar a que cada uno termine:
   - `automl_training_pipeline` con los parámetros por defecto (`config/config.yaml`; registra `automl-venta-financiera`). La corrida del parcial tardó cerca de 1 h 40 min. Como la búsqueda tiene límite de tiempo, el campeón puede variar un poco entre máquinas. No usar `config/smoke.yaml` para resultados.
   - `monto_training_pipeline` (registra `cartera-monto`; en nuestra corrida tardó 1 h 49 min).
   - `fuga_training_pipeline` (registra `cartera-fuga`).

   Si ya existe el MLflow de la P3 en otro volumen de Docker, `scripts/importar_champion_propension.py` copia el campeón de propensión sin reentrenar (así se hizo en nuestra corrida).
2. Lanzar `cartera_inference_pipeline` con `{"mes": "p7"}`; dispara el monitoreo y el tablero.
3. Repetir para p8 a p12 **en orden**, esperando que termine el monitoreo anterior (la migración y la tendencia usan el historial).

Un mes nuevo (p13) se procesa igual: copiar sus CSV y lanzar el DAG con `{"mes": "p13"}`.

## Proyecto Final: champion/challenger, alertas y aprobación

Contratos completos: [`docs/contrato_integracion_v1.md`](docs/contrato_integracion_v1.md). Detalle de D20/D21: [`docs/persona1_d20_d21.md`](docs/persona1_d20_d21.md).

CI/CD/CT: [alcance y estado de entrega](docs/cd_ct.md).

**Flujo.** Monitoreo mensual (C3) → alertas tempranas (C4) → D20 decide si conviene preparar un challenger → el entrenamiento registra la nueva versión como `challenger` → D21 compara champion y challenger sobre los mismos periodos OOT y la misma cohorte → si cumple, queda `pendiente_aprobacion` → la promoción exige autorización humana verificable.

| Componente | Archivo | Salida |
|---|---|---|
| Monitoreo (C3) | `src/cartera/monitoreo.py` | `reports/data/monitoreo_<periodo>.json` |
| Alertas tempranas (C4) | `src/cartera/alertas.py` | `reports/data/alertas_tempranas_<periodo>.json` |
| D20 · gatillo | `src/cartera/politicas_challenger.py` | `reports/data/decision_d20_<periodo>.json` |
| D21 · comparación | `src/cartera/comparar_challenger.py`, `src/cartera/cohortes.py` | decisión `rechazado` / `pendiente_aprobacion` |
| Entrada D21 de fuga | `scripts/entrada_d21_fuga.py` | `data/output/fuga/<corrida>/entrada_d21.json` |
| Registro y promoción | `src/cartera/registro_challenger.py` | alias `challenger`; promoción y rollback controlados |

**Alertas tempranas.** Se derivan de C3 sin recalcular nada: todo indicador en ámbar o rojo (incluidas las preventivas por tendencia) pasa a una alerta con severidad `media`/`alta`, valor observado, referencia, umbral, motivo, acción recomendada y la sección de configuración de la que sale el umbral. Se generan al terminar cada monitoreo; el tablero no las lee.

**D21 para fuga.** Para cada periodo OOT exige: mismo `n` y mismo `cohorte_hash` (SHA-256 de `partition` + `key_value` de las filas evaluadas); mejora de `captura_interes` (top 20 %) de al menos **0.01 absoluto**; AUC del challenger ≥ champion; y O/E del challenger entre 0.8 y 1.2. Para preparar la entrada del champion vigente:

```bash
python -m scripts.entrada_d21_fuga --run fuga-af878e39e1f7cde1
```

**Resguardos.** Ningún pipeline de entrenamiento mueve `champion` (monto: `tests/test_monto_training_dag_safety.py`; fuga: `tests/test_fuga_training_safety.py`). `promover_challenger()` solo actúa con D21 `pendiente_aprobacion`, un aprobador identificado y un verificador de autorización que devuelva `True`.

### Limitaciones

- **D21 integrado solo para fuga.** Monto y propensión no generan todavía una evaluación pareada champion/challenger sobre la misma cohorte ni `cohorte_hash`.
- **Aprobación humana.** No hay verificador de autorización real ni DAG de aprobación, por lo que la promoción permanece bloqueada. El botón del tablero no está conectado.
- El champion de fuga (v4) se entrenó antes de `cohorte_hash`; su entrada D21 recalcula la huella con el `dataset.joblib` de la misma corrida y verifica que el número de filas coincida.

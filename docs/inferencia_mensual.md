# Inferencia mensual P3

Inferencia mensual de p7 a p10 con el campeón registrado: cálculo del TLV, asignación de grupos de ejecución y DAG de inferencia.
Al terminar, el DAG dispara el monitoreo (`disparar_monitoreo`). Las validaciones de resultados están en
[VALIDACION_INFERENCIA_P3.md](VALIDACION_INFERENCIA_P3.md) y el monitoreo en [resultados_monitoreo.md](resultados_monitoreo.md).

## Qué agrega

| Archivo | Contenido |
|---|---|
| `src/inference.py` | Tareas del mes: `cargar_datos`, `preprocesar_datos`, `generar_scores`, `posprocesar`, `registrar_inferencia`. |
| `src/posprocessing.py` | `puntuar` (TLV) y `grupos_mes` (grupo de ejecución 1-10). |
| `dags/inference_dag.py` | DAG `automl_inference_pipeline`, un mes por ejecución. |
| `config/config.yaml` | Secciones `inference` y `postprocessing`. |
| `tests/test_inferencia.py` | Pruebas sin Docker, Airflow ni MLflow (champion falso). |

## Cómo correrlo

```bash
airflow dags trigger automl_inference_pipeline --conf '{"mes": "p7"}'   # p7, p8, p9 o p10
```

Entrada: `data/input/<mes>_extrac.csv`. El champion no se reentrena: se carga del Model Registry por el alias
configurado en `registry` y se rechaza si no es el algoritmo de `inference.expected_algorithm`.

```bash
python -m pytest tests/test_inferencia.py
```

## Qué hace cada paso

1. **cargar_datos**: lee el mes, descarta el target, valida columnas y fija la carpeta de la corrida.
2. **preprocesar_datos**: aplica el preprocesamiento ya ajustado del champion.
3. **generar_scores**: `predict_proba` del estimador; falla si algún score no es finito o sale de [0, 1].
4. **posprocesar**: calcula TLV y grupo de ejecución.
5. **registrar_inferencia**: run de MLflow (experimento `<exp>-inference`) con tags de modelo, mes y datos.
6. **disparar_monitoreo**: lanza `automl_monitoring_pipeline` sin esperar su resultado.

TLV = `prob × prob_value_contact × ln(monto + 1) × prob_frescura`, con `prob_frescura` según `grp_campecs06m`
(`postprocessing.freshness_prob`). Nulos de contacto se rellenan con `contact_fill`; monto nulo cuenta como 0.

## Salidas (contrato para monitoreo y validación)

Carpeta: `data/output/inference/<mes>/<clave>/`. La clave es un hash de mes, datos, versión del modelo y la
sección `postprocessing`: la misma entrada, modelo y configuración reutilizan carpeta y run de MLflow (idempotente).

| Archivo | Contenido |
|---|---|
| `scores_clientes.csv` | `codunicocli`, `prob`, `puntuacion_tlv`, `grupo_ejec_tlv` |
| `resumen_grupos.csv` | `grupo_ejec_tlv`, `clientes`, `pct` |
| `compute_logs.json` | tiempo, CPU y RAM por tarea |
| `inference_context.json` | mes, clave, versión del modelo, `inference_run_id`; punto de entrada para monitorear o validar |

Convención: `grupo_ejec_tlv` 1 = 5 % de mayor TLV y 10 = 3,5 % de menor TLV (cortes `postprocessing.dist_ge`).

## Ejecución real y límites

p7 a p10 se ejecutaron en Airflow (Docker) con el champion CatBoost registrado (versión 1) y los CSV del curso, con
inferencia y monitoreo en éxito. Las pruebas automatizadas usan un champion falso y datos sintéticos.

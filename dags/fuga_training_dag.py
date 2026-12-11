"""DAG del modelo de fuga.

validate_data → prepare_data → hpo.<9 modelos> → select_hpo → train → get_best_model
              → calibrate → backtesting → register_champion → generate_report

Prueba rápida: lanzar con {"n_trials": 1, "sample_fraction": 0.1} (registra en cartera-fuga-prueba).
Corrida real: lanzar sin parámetros (15 trials, 100 % de compradores).

No mueve el alias ``champion``: registra la versión como ``challenger``; la promoción
debe pasar por D21 y aprobación humana.
"""
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator
from airflow.utils.task_group import TaskGroup

ROOT = Path(os.environ.get("AUTOML_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CFG = yaml.safe_load((ROOT / "config" / "fuga.yaml").read_text(encoding="utf-8"))
MODELOS = ["xgb", "lgbm", "catb", "logistic_regression", "random_forest", "ridge_classifier",
           "adaboost", "gradient_boosting_sklearn", "extra_trees"]


def correr(etapa, modelo=None, **context):
    from src.fuga import pipeline
    os.environ["AIRFLOW_CTX_DAG_RUN_ID"] = str(context["run_id"])
    p = context["params"]
    cfg = pipeline.cargar_config(n_trials=p.get("n_trials"), sample_fraction=p.get("sample_fraction"))
    key = None if etapa == "validate_data" else context["ti"].xcom_pull(task_ids="validate_data")
    return pipeline.ejecutar(etapa, cfg, key, modelo)


with DAG(
    dag_id=CFG["airflow"]["dag_id"],
    description="Fuga (cancela_3m): HPO de 9 modelos, GetBestModel, calibración, backtesting y registro",
    schedule=None,
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    params={"n_trials": Param(None, type=["integer", "null"]),
            "sample_fraction": Param(None, type=["number", "null"])},
    tags=["mlops", "cartera", "fuga"],
    doc_md=__doc__,
) as dag:

    def tarea(etapa, task_id=None, modelo=None, **kw):
        return PythonOperator(task_id=task_id or etapa, python_callable=correr,
                              op_kwargs={"etapa": etapa, "modelo": modelo}, **kw)

    validate, prepare = tarea("validate_data"), tarea("prepare_data")
    with TaskGroup("hpo") as hpo:
        for m in MODELOS:
            tarea("hpo_model", task_id=m, modelo=m, pool=CFG["airflow"]["pool"])
    resto = [tarea(e) for e in ("select_hpo", "train", "get_best_model", "calibrate", "backtesting",
                                "register_champion", "generate_report")]
    validate >> prepare >> hpo >> resto[0]
    for a, b in zip(resto, resto[1:]):
        a >> b

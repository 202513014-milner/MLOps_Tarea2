"""Entrenamiento y registro del modelo 2 (monto de adquisición) para P4.

Se ejecuta dentro de la misma imagen Docker que Airflow y registra el modelo como
``cartera-monto@champion``, el nombre que consume la inferencia de la cartera.
"""
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import PythonOperator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MONTO_CONFIG_PATH = PROJECT_ROOT / "config" / "monto.yaml"
COMMON_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _leer_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _entrenar_monto(**context):
    """Entrena, registra la versión y mueve el alias del modelo de monto."""
    cfg = _leer_yaml(MONTO_CONFIG_PATH)
    common = _leer_yaml(COMMON_CONFIG_PATH)

    # Mantener las rutas compatibles con los volúmenes DATA_* de docker-compose.
    input_env = os.environ.get("DATA_INPUT_DIR")
    output_env = os.environ.get("DATA_OUTPUT_DIR")
    if input_env:
        cfg["input_dir"] = input_env
    else:
        input_path = Path(cfg["input_dir"])
        cfg["input_dir"] = str(input_path if input_path.is_absolute() else PROJECT_ROOT / input_path)
    if output_env:
        cfg["output_dir"] = str(Path(output_env) / "model2_monto_adquisicion")
    else:
        output_path = Path(cfg["output_dir"])
        cfg["output_dir"] = str(output_path if output_path.is_absolute() else PROJECT_ROOT / output_path)

    # Una sola fuente de verdad para el contrato de registro/consumo de la cartera.
    modelo_cartera = common["cartera"]["modelos"]["monto"]
    cfg.setdefault("mlflow", {}).update({
        "enabled": True,
        "registered_model_name": modelo_cartera["registry_name"],
        "alias": modelo_cartera["alias"],
        "promote_champion": bool(context.get("params", {}).get("promote_champion", True)),
    })
    if not (os.environ.get("MLFLOW_TRACKING_URI") or cfg["mlflow"].get("tracking_uri")):
        raise RuntimeError("El DAG requiere MLFLOW_TRACKING_URI; en Compose debe ser http://mlflow:5000")

    # Airflow ya expone AIRFLOW_CTX_*, pero se fija el run ID también para ejecuciones de prueba.
    os.environ["AIRFLOW_CTX_DAG_RUN_ID"] = str(context["run_id"])

    from src.monto.training import entrenar

    resultado = entrenar(cfg)
    tracking = resultado.get("tracking") or {}
    return {
        "model_name": resultado["metadata"]["model_name"],
        "registered_model": tracking.get("registered_model", modelo_cartera["registry_name"]),
        "model_version": tracking.get("version"),
        "alias_promoted": tracking.get("alias_promoted", False),
        "mlflow_run_id": tracking.get("run_id"),
        "airflow_dag_run_id": str(context["run_id"]),
        "validation_mae_soles": float(resultado["metadata"]["validation_mae_soles"]),
        "backtesting_file": str(Path(cfg["output_dir"]) / "backtesting_p7_p12.csv"),
    }


with DAG(
    dag_id="monto_training_pipeline",
    description="Entrena y registra monto; puede promover cartera-monto@champion",
    schedule=None,
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(seconds=60),
        "execution_timeout": timedelta(hours=6),
    },
    params={
        "promote_champion": Param(True, type="boolean",
                                   description="El DAG registra el candidato aprobado bajo el alias champion."),
    },
    tags=["p4", "cartera", "monto", "training"],
    doc_md=__doc__,
) as dag:
    PythonOperator(task_id="entrenar_y_registrar_monto", python_callable=_entrenar_monto,
                   pool="automl_compute")

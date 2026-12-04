"""Inferencia de la cartera, un mes por ejecución: --conf '{"mes": "p7"}'. Luego dispara el monitoreo."""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from src.cartera.comun_io import cargar_config

CFG = cargar_config()


def _inferir(dag_run, ti, **_):
    from src.cartera.inferencia import puntuar_mes
    mes = (dag_run.conf or {}).get("mes")
    if not mes:
        raise ValueError('Indica el mes: --conf \'{"mes": "p7"}\'')
    puntuar_mes(CFG, mes, reintentos=ti.try_number - 1)
    return mes


with DAG(dag_id=CFG["cartera_inferencia"]["dag_id"], start_date=datetime(2026, 1, 1), schedule=None,
         catchup=False, max_active_runs=1, tags=["p4", "cartera"],
         default_args={"owner": "mlops", "retries": 1, "retry_delay": timedelta(seconds=30)}) as dag:
    inferir = PythonOperator(task_id="puntuar_cartera", python_callable=_inferir)
    monitorear = TriggerDagRunOperator(task_id="disparar_monitoreo",
                                       trigger_dag_id=CFG["cartera_monitoreo"]["dag_id"],
                                       conf={"mes": "{{ ti.xcom_pull(task_ids='puntuar_cartera') }}"})
    inferir >> monitorear

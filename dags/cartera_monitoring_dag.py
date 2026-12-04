"""Monitoreo de la cartera para un mes y tablero. Ejecutar los meses en orden (usa el historial anterior)."""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.cartera.comun_io import cargar_config

CFG = cargar_config()


def _monitorear(dag_run, ti, **_):
    from src.cartera.monitoreo import monitorear_mes
    return str(monitorear_mes(CFG, dag_run.conf["mes"], reintentos=ti.try_number - 1))


def _tablero():
    from src.cartera.tablero import generar
    return str(generar(CFG))  # recibe toda la config (acordado con el integrante 3)


with DAG(dag_id=CFG["cartera_monitoreo"]["dag_id"], start_date=datetime(2026, 1, 1), schedule=None,
         catchup=False, max_active_runs=1, tags=["p4", "cartera"],
         default_args={"owner": "mlops", "retries": 1, "retry_delay": timedelta(seconds=30)}) as dag:
    monitorear = PythonOperator(task_id="monitorear_cartera", python_callable=_monitorear)
    tablero = PythonOperator(task_id="generar_tablero", python_callable=_tablero)
    monitorear >> tablero

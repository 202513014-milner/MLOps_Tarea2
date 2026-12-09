"""Monitoreo de la cartera para un mes y tablero. Ejecutar los meses en orden (usa el historial anterior)."""
import time
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.cartera.comun_io import cargar_config

CFG = cargar_config()


def _monitorear(dag_run, ti, **_):
    from src.cartera.monitoreo import monitorear_mes
    return str(monitorear_mes(CFG, dag_run.conf["mes"], reintentos=ti.try_number - 1))


def _tablero(dag_run, ti, **_):
    from src.cartera.monitoreo import anotar_tablero
    from src.cartera.tablero_final import generar_final as generar
    inicio = time.time()
    ruta = generar(CFG)  # recibe toda la config (acordado con el integrante 3)
    from src.cartera.tablero_vista import generar_vista
    ruta = generar_vista(CFG)  # tablero final por niveles, con el análisis generado desde los monitoreos
    anotar_tablero(CFG, dag_run.conf["mes"], time.time() - inicio, ti.try_number - 1)
    return str(ruta)



def _evaluar_d20(dag_run, **_):
    """Evalua D20 y guarda la decision sin iniciar entrenamientos."""
    import json
    from src.cartera.comun_io import dir_monitoreo
    from src.cartera.politicas_challenger import evaluar_gatillo

    mes = dag_run.conf["mes"]
    carpeta = dir_monitoreo(CFG)
    origen = carpeta / f"monitoreo_{mes}.json"

    reporte = json.loads(origen.read_text(encoding="utf-8"))
    decision = evaluar_gatillo(reporte, CFG)

    destino = carpeta / f"decision_d20_{mes}.json"
    destino.write_text(
        json.dumps(decision, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return str(destino)

with DAG(dag_id=CFG["cartera_monitoreo"]["dag_id"], start_date=datetime(2026, 1, 1), schedule=None,
         catchup=False, max_active_runs=1, tags=["p4", "cartera"],
         default_args={"owner": "mlops", "retries": 1, "retry_delay": timedelta(seconds=30)}) as dag:
    monitorear = PythonOperator(task_id="monitorear_cartera", python_callable=_monitorear)
    evaluar_d20 = PythonOperator(task_id="evaluar_gatillo_d20", python_callable=_evaluar_d20)
    tablero = PythonOperator(task_id="generar_tablero", python_callable=_tablero)
    monitorear >> evaluar_d20 >> tablero

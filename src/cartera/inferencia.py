"""Integrante 2. Inferencia mensual de la cartera (contrato C2).

Uso: python -m src.cartera.inferencia --mes p7        (o --mes todos: p7 en adelante)
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.cartera import comun_io as io
from src.cartera.comun import contratos, datos


def asignar_grupos(ganancia, dist):
    """Grupo 1 = mayor ganancia esperada. rank(first) evita cortes repetidos por empates."""
    n = len(dist) - 1
    return pd.qcut(pd.Series(ganancia).rank(method="first"), q=dist, labels=list(range(n, 0, -1))).astype(int)


def puntuar(df, modelos, cfg):
    """Aplica los tres modelos a un mes sin targets y arma ganancia y grupos."""
    ci, col = cfg["cartera_inferencia"], cfg["cartera"]["col_ganancia"]
    pred = {n: np.asarray(io.predecir(m, n, df), float) for n, (m, _) in modelos.items()}
    monto = np.clip(pred["monto"], 0, None)
    if ci["tope_monto_oferta"]:
        monto = np.minimum(monto, pd.to_numeric(df["monto"], errors="coerce").fillna(np.inf).to_numpy())
    out = df[["key_value", "partition"]].reset_index(drop=True)
    out["p_toma"], out["monto_estimado"], out["p_cancela"] = pred["propension"], monto, pred["fuga"]
    out[col] = contratos.ganancia(out.p_toma, out.monto_estimado, out.p_cancela)
    out["grupo_ejec"] = asignar_grupos(out[col], ci["grupos_dist"]).to_numpy()
    contratos.validar_scores(out, col)
    return out


def correcciones(modelos):
    """Corrección de balanceo aplicada a cada modelo; si cambia, los scores guardados ya no sirven."""
    return {n: getattr(m, "prevalencia_real_", None) for n, (m, _) in modelos.items()}


def puntuar_mes(cfg, mes, modelos=None, reintentos=0):
    """Puntúa un mes y guarda scores, resumen por grupo y contexto. Devuelve la ruta de los scores."""
    inicio, cpu = time.time(), time.process_time()
    modelos = modelos or io.cargar_modelos(cfg)
    df = datos.cargar_particion(cfg["input_dir"], mes, con_targets=False)
    out = puntuar(df, modelos, cfg)
    col = cfg["cartera"]["col_ganancia"]
    d = io.dir_salida(cfg) / mes
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "scores_cartera.csv", index=False)
    resumen = out.groupby("grupo_ejec").agg(clientes=("key_value", "size"), ganancia_esperada=(col, "sum"))
    resumen.to_csv(d / "resumen_grupos.csv")
    ctx = {"mes": mes, "n_clientes": len(out), "simulado": io.es_simulado(cfg),
           "modelos": {n: i for n, (_, i) in modelos.items()}, "correccion": correcciones(modelos), "segundos": round(time.time() - inicio, 2),
           "cpu_segundos": round(time.process_time() - cpu, 2), "ram_max_mb": io.ram_max_mb(), "reintentos": reintentos}
    io.guardar_json(d / "contexto.json", ctx)
    tags = {"mes": mes, **{f"{n}_version": i["version"] for n, i in ctx["modelos"].items()},
            **{f"{n}_train_run_id": i["run_id"] for n, i in ctx["modelos"].items()}}
    io.registrar(cfg, "inferencia", f"inferencia_{mes}", tags,
                 {"n_clientes": len(out), "ganancia_total": out[col].sum(), "segundos": ctx["segundos"],
                  "cpu_segundos": ctx["cpu_segundos"], "ram_max_mb": ctx["ram_max_mb"], "reintentos": reintentos},
                 [d / "resumen_grupos.csv", d / "contexto.json"])
    return d / "scores_cartera.csv"


def meses_a_procesar(cfg, mes):
    if mes != "todos":
        return [mes]
    ultimo_ref = max(int(m[1:]) for m in cfg["cartera_monitoreo"]["meses_referencia_score"])
    return [m for m in datos.meses_disponibles(cfg["input_dir"]) if int(m[1:]) > ultimo_ref]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--mes", default="todos")
    args = a.parse_args()
    cfg = io.cargar_config()
    modelos = io.cargar_modelos(cfg)
    for m in meses_a_procesar(cfg, args.mes):
        print(puntuar_mes(cfg, m, modelos), flush=True)

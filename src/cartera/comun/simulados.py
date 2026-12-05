"""Datos de mentira que cumplen los contratos, para avanzar sin esperar a nadie.

Solo para desarrollo: nunca van al tablero entregado ni a MLflow como resultados.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cartera.comun import contratos


class ModeloSimulado:
    """Imita un Pipeline registrado (contrato C1)."""

    def __init__(self, tipo, columnas=("monto", "ingreso_neto"), seed=0):
        self.tipo, self.feature_names_in_, self.seed = tipo, np.array(columnas), seed

    def predict(self, X):
        u = np.random.default_rng(self.seed).random(len(X))
        return 1000 + 30000 * u if self.tipo == "regresion" else (u > 0.5).astype(int)

    def predict_proba(self, X):
        p = np.random.default_rng(self.seed).beta(2, 20, len(X))
        return np.column_stack([1 - p, p])


def scores(mes="p7", n=1000, seed=0):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"key_value": [f"SIM{i:06d}" for i in range(n)], "partition": mes,
                       "p_toma": r.beta(2, 40, n), "monto_estimado": r.uniform(1000, 40000, n),
                       "p_cancela": r.beta(2, 8, n)})
    df["ganancia_esperada"] = contratos.ganancia(df.p_toma, df.monto_estimado, df.p_cancela)
    df["grupo_ejec"] = pd.qcut(df.ganancia_esperada.rank(method="first"), 10,
                               labels=list(range(10, 0, -1))).astype(int)
    return df


def monitoreo(mes="p7", seed=0):
    r = np.random.default_rng(seed)
    plantilla = [("data_drift", "psi_ponderado", "temprana"), ("score_drift", "psi_score", "temprana"),
                 ("performance", "desempeno", "directo"), ("negocio", "ganancia_top20", "directo"),
                 ("operativo", "duracion_dag", "temprana")]
    indicadores = []
    for modelo in ("propension", "monto", "fuga"):
        for nivel, nombre, tipo in plantilla:
            estado = str(r.choice(["verde", "ambar", "rojo"], p=[0.7, 0.2, 0.1]))
            indicadores.append({"modelo": modelo, "nivel": nivel, "indicador": nombre, "segmento": "total",
                                "valor": round(float(r.random()), 4), "referencia": 0.1, "estado": estado,
                                "tipo": tipo, "accion": "" if estado == "verde" else "SIMULADO: revisar"})
    return {"mes": mes, "simulado": True, "indicadores": indicadores,
            "migracion": [{"modelo": "propension", "de": i, "a": j, "pct": 100 / 10}
                          for i in range(1, 11) for j in range(1, 11)],
            "grupos": [{"grupo": g, "clientes": 100, "ganancia_esperada": 1000 / g,
                        "ganancia_real": 900 / g, "tasa_venta": 0.2 / g} for g in range(1, 11)]}


if __name__ == "__main__":
    destino = Path(sys.argv[1] if len(sys.argv) > 1 else "data/output/simulado")
    destino.mkdir(parents=True, exist_ok=True)
    for i in range(7, 13):
        mes = f"p{i}"
        s, m = scores(mes, seed=i), monitoreo(mes, seed=i)
        contratos.validar_scores(s)
        contratos.validar_monitoreo(m)
        s.to_csv(destino / f"scores_{mes}.csv", index=False)
        (destino / f"monitoreo_{mes}.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"Datos simulados en {destino}")

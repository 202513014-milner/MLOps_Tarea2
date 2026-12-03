"""Compara el modelo de fuga con las N variables de mayor SHAP, con los mismos parámetros y cortes.

Regla fijada antes de comparar: el grupo más pequeño cuyo AUC de validación no baje más de 0.005
respecto de usar todas las variables. Solo usa p1-p6; no cambia el pipeline ni el modelo registrado.

Uso (después de scripts/fuga_shap.py):
    docker compose exec airflow-scheduler python scripts/fuga_seleccion.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fuga import pipeline as fp  # noqa: E402

TAMANOS = (10, 20, 40)
MAX_BAJA_AUC = 0.005


def main():
    cfg = fp.cargar_config()
    if cfg.get("variables"):  # no sobrescribir la evidencia de la selección
        sys.exit("La selección ya se aplicó. Para repetirla, quita `variables` de config/fuga.yaml y corre el DAG.")
    key, _ = fp.run_key(cfg)
    d = fp._dir(cfg, key)
    ranking_csv = fp.ROOT / "reports" / "data" / "fuga_shap.csv"
    if not (d / "get_best_model.json").is_file() or not ranking_csv.is_file():
        sys.exit("Faltan la corrida terminada o reports/data/fuga_shap.csv (scripts/fuga_shap.py).")
    nombre = fp._leer(d / "get_best_model.json")["campeon"]
    params = fp._leer(d / "train.json")[nombre]["params"]
    meses, cols = fp._datos(cfg, key)
    ranking = pd.read_csv(ranking_csv)
    orden = ranking.sort_values("peso_medio", ascending=False)["variable"].tolist()
    if set(orden) != set(cols):
        sys.exit("El ranking SHAP no corresponde a las variables de la corrida: repetir fuga_shap.py.")
    con_peso = int((ranking["peso_medio"] > 0).sum())
    tamanos = sorted({n for n in (*TAMANOS, con_peso, len(cols)) if n <= len(cols)})

    filas = []
    for n in tamanos:
        elegidas = cols if n == len(cols) else orden[:n]
        folds, _, _ = fp._validar(cfg, meses, elegidas, nombre, params)
        auc = float(np.mean([f["auc"] for f in folds]))
        train = float(np.mean([f["auc_train"] for f in folds]))
        filas.append({"variables": n, "auc": auc, "decay_percent": fp.calcular_decay(train, auc),
                      "captura_top_20": float(np.mean([f["captura"] for f in folds])),
                      **{f"auc_{f['mes']}": f["auc"] for f in folds}})
        print(f"{n} variables listo", flush=True)

    t = pd.DataFrame(filas)
    todas = t.loc[t["variables"] == len(cols), "auc"].iloc[0]
    t["baja_auc"] = todas - t["auc"]
    t["cumple"] = t["baja_auc"] <= MAX_BAJA_AUC
    salida = fp.ROOT / "reports" / "data" / "fuga_seleccion.csv"
    t.to_csv(salida, index=False)
    print(f"\nModelo: {nombre}\n" + t.round(4).to_string(index=False))
    print(f"\nGrupo más pequeño que cumple la regla: {int(t[t['cumple']]['variables'].min())} variables")
    print(f"Guardado en {salida}")


if __name__ == "__main__":
    main()

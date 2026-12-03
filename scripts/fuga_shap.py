"""Importancia SHAP de las variables de fuga, calculada solo dentro de p1-p6.

Para cada corte con rezago se entrena con sus meses y se explica el mes de validación.
No toca p7-p9, no cambia el pipeline ni el modelo registrado.

Uso (con la corrida del DAG terminada):
    docker compose exec airflow-scheduler python scripts/fuga_shap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.explicabilidad import _columnas_salida, importancia_shap  # noqa: E402
from src.fuga import pipeline as fp  # noqa: E402

BOOSTING = ("catb", "xgb", "lgbm")
MUESTRA = 5000


def shap_por_variable(nombre, pipe, X, semilla):
    """Media de |SHAP| (log-odds) por variable original; las dummies se suman por cliente."""
    if nombre == "catb":
        return pd.Series(importancia_shap(pipe, X, MUESTRA, semilla))
    muestra = X.sample(n=min(MUESTRA, len(X)), random_state=semilla)
    prep, modelo = pipe.named_steps["preprocessing"], pipe.named_steps["model"]
    matriz = np.asarray(prep.transform(muestra))
    if nombre == "xgb":
        import xgboost as xgb
        valores = modelo.get_booster().predict(xgb.DMatrix(matriz), pred_contribs=True)
    else:
        valores = modelo.booster_.predict(matriz, pred_contrib=True)
    por_variable = pd.DataFrame(valores[:, :-1], columns=_columnas_salida(prep)).T.groupby(level=0).sum().T
    return por_variable.abs().mean()


def main():
    cfg = fp.cargar_config()
    if cfg.get("variables"):  # no sobrescribir la evidencia de la selección
        sys.exit("La selección ya se aplicó. Para repetirla, quita `variables` de config/fuga.yaml y corre el DAG.")
    key, _ = fp.run_key(cfg)
    d = fp._dir(cfg, key)
    if not (d / "get_best_model.json").is_file():
        sys.exit(f"No hay una corrida terminada para el código y datos actuales ({key}). Ejecuta antes el DAG.")
    res = fp._leer(d / "train.json")
    campeon = fp._leer(d / "get_best_model.json")["campeon"]
    # TreeSHAP nativo solo en los boosting: si gana otro, se usa el mejor boosting por AUC y se informa.
    nombre = campeon if campeon in BOOSTING else max(BOOSTING, key=lambda n: res[n]["performance"]["auc_test"])
    meses, cols = fp._datos(cfg, key)
    tabla = {}
    for entrenan, valida in fp.cortes(cfg):
        tr = fp._juntar(meses, entrenan)
        y = tr[fp.TARGET].astype(int)
        pipe = fp.nuevo_pipeline(cfg, nombre, tr[cols], y, res[nombre]["params"]).fit(tr[cols], y)
        imp = shap_por_variable(nombre, pipe, meses[valida][cols], cfg["random_seed"])
        tabla[valida] = imp / imp.sum()  # parte del total, comparable entre cortes
        print(f"SHAP {valida} listo", flush=True)
    t = pd.DataFrame(tabla).reindex(cols).fillna(0)
    rangos = t.rank(ascending=False, method="min").astype(int)
    for mes in list(tabla):
        t[f"rango_{mes}"] = rangos[mes]
    t["peso_medio"] = t[list(tabla)].mean(axis=1)
    t = t.sort_values("peso_medio", ascending=False)
    t["acumulado"] = t["peso_medio"].cumsum()
    t.index.name = "variable"
    salida = fp.ROOT / "reports" / "data" / "fuga_shap.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(salida)
    print(f"\nCampeón: {campeon} | SHAP calculado con: {nombre}")
    print(t[["peso_medio", "acumulado"] + [f"rango_{m}" for m in tabla]].head(30).round(4).to_string())
    for n in (20, 40, 60):
        if n < len(t):
            print(f"Las primeras {n} variables suman {t['acumulado'].iloc[n - 1]:.1%} de la importancia")
    print(f"Variables con importancia cero en los tres cortes: {int((t['peso_medio'] == 0).sum())} de {len(t)}")
    print(f"Guardado en {salida}")


if __name__ == "__main__":
    main()

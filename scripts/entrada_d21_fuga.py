"""Arma la entrada de D21 (champion o challenger) a partir de una corrida de fuga.

Uso:
    python -m scripts.entrada_d21_fuga --run fuga-af878e39e1f7cde1

Lee ``data/output/fuga/<run>/``: ``register_champion.json`` (versión y run_id),
``backtesting.json`` (métricas OOT por mes) y, si el backtesting es anterior a
``cohorte_hash``, recalcula la huella con ``dataset.joblib``, que contiene las
mismas filas que se evaluaron. Escribe ``entrada_d21.json`` en la misma carpeta.
No reentrena, no registra en MLflow y no toca aliases.

Métricas por periodo que exige D21 para fuga:
- ``auc``: AUC OOT del mes.
- ``captura_interes``: captura del interés en riesgo en el top ``business_metric.top_fraction``.
- ``oe``: tasa observada / probabilidad media predicha (calibración O/E).
"""
import argparse
import json
from pathlib import Path

import yaml

from src.cartera.cohortes import huella_cohorte


def construir_entrada(run_dir, cfg, dataset=None):
    run_dir = Path(run_dir)
    reg = json.loads((run_dir / "register_champion.json").read_text(encoding="utf-8"))
    bt = json.loads((run_dir / "backtesting.json").read_text(encoding="utf-8"))
    top = int(round(cfg["business_metric"]["top_fraction"] * 100))
    entrenamiento = set(cfg["train_meses"])
    periodos = []
    for fila in bt["meses"]:
        mes = fila["mes"]
        if mes in entrenamiento:
            raise ValueError(f"{mes} se usó para entrenar; no es OOT")
        huella = fila.get("cohorte_hash")
        if huella is None:
            if dataset is None:
                import joblib
                dataset = joblib.load(run_dir / "dataset.joblib")
            df = dataset[mes]
            if len(df) != fila["n"]:
                raise ValueError(f"{mes}: dataset.joblib tiene {len(df)} filas y el backtesting {fila['n']}")
            huella = huella_cohorte(df)
        if not fila.get("prob_media"):
            raise ValueError(f"{mes}: prob_media ausente o cero; no se puede calcular O/E")
        periodos.append({
            "mes": mes,
            "n": int(fila["n"]),
            "cohorte_hash": huella,
            "evaluacion_oot": True,
            "target_maduro": fila.get("tasa_real") is not None,
            "auc": float(fila["auc"]),
            "captura_interes": float(fila[f"captura_top_{top}"]),
            "oe": float(fila["tasa_real"]) / float(fila["prob_media"]),
        })
    return {"modelo": "fuga", "registro": reg["registro"], "version": str(reg["version"]),
            "run_id": reg["run_id"], "corrida": run_dir.name, "periodos": periodos}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="carpeta de la corrida en <output_dir>/fuga/")
    ap.add_argument("--config", default="config/fuga.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    run_dir = Path(cfg["output_dir"]) / "fuga" / a.run
    entrada = construir_entrada(run_dir, cfg)
    destino = run_dir / "entrada_d21.json"
    destino.write_text(json.dumps(entrada, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{destino} — fuga v{entrada['version']}, periodos {[p['mes'] for p in entrada['periodos']]}")


if __name__ == "__main__":
    main()

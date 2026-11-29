"""Grafica la evolucion del PSI del score y de las variables mas inestables (p7-p10).

Uso: python scripts/graficos_monitoreo.py [carpeta_con_<mes>_monitoring_report.json] [carpeta_salida]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MESES = ["p7", "p8", "p9", "p10"]


def main(reportes="docs/evidencias/monitoreo_p3/reports", salida="docs/img", top=5):
    """Lee los 4 reportes y guarda psi_score_evolucion.png y psi_variables_inestables.png."""
    reps = {m: json.loads((Path(reportes) / f"{m}_monitoring_report.json").read_text(encoding="utf-8")) for m in MESES}
    Path(salida).mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(MESES, [reps[m]["probabilidad"]["psi"] for m in MESES], marker="o")
    ax.axhline(0.10, ls="--", c="orange", label="moderado 0.10")
    ax.axhline(0.25, ls="--", c="red", label="alto 0.25")
    ax.set(title="PSI del score por mes (referencia p6)", ylabel="PSI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(salida) / "psi_score_evolucion.png", dpi=130)

    exp = reps[MESES[-1]].get("explicabilidad", {})
    if exp.get("disponible"):  # importancia SHAP frente a drift del ultimo mes
        nombres = exp["top_referencia"][::-1]
        colores = {"estable": "gray", "moderado": "orange", "alto": "red"}
        fig_s, ax_s = plt.subplots(figsize=(7, 4))
        ax_s.barh(nombres, [exp["variables"][c]["shap_mes"] for c in nombres],
                  color=[colores[exp["variables"][c]["nivel"]] for c in nombres])
        ax_s.set(title=f"Importancia SHAP en {MESES[-1]} (color = nivel de drift)", xlabel="media |SHAP|")
        fig_s.tight_layout()
        fig_s.savefig(Path(salida) / "shap_importancia_drift.png", dpi=130)

    maximo = {c: max(reps[m]["variables_predictoras"][c]["psi"] for m in MESES) for c in reps["p7"]["variables_predictoras"]}
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in sorted(maximo, key=maximo.get, reverse=True)[:top]:
        ax.plot(MESES, [reps[m]["variables_predictoras"][c]["psi"] for m in MESES], marker="o", label=c)
    ax.axhline(0.25, ls="--", c="red")
    ax.set_yscale("log")
    ax.set(title=f"PSI de las {top} variables mas inestables (escala log)", ylabel="PSI")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(salida) / "psi_variables_inestables.png", dpi=130)


if __name__ == "__main__":
    main(*sys.argv[1:3])

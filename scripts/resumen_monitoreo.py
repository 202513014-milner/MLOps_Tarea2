"""Copia los reportes nuevos a docs/evidencias y genera docs/resultados_monitoreo.md.

Uso (despues de correr p7-p10): python scripts/resumen_monitoreo.py
Solo usa la libreria estandar.
"""
import json
import shutil
from pathlib import Path

MESES = ["p7", "p8", "p9", "p10"]


def ultimo_reporte(mes):
    """Reporte mas reciente del mes; falla si falta o es de la version anterior."""
    candidatos = list(Path("data/output/inference", mes).glob("*/monitoring_report.json"))
    if not candidatos:
        raise SystemExit(f"Falta el reporte de {mes}.")
    ruta = max(candidatos, key=lambda p: p.stat().st_mtime)
    rep = json.loads(ruta.read_text(encoding="utf-8"))
    if "ks" not in rep:
        raise SystemExit(f"{ruta} es de la version anterior: vuelve a ejecutar {mes}.")
    return ruta, rep


def main():
    """Genera la copia de evidencias y las tablas en markdown."""
    destino = Path("docs/evidencias/monitoreo_p3/reports")
    destino.mkdir(parents=True, exist_ok=True)
    reps = {}
    for mes in MESES:
        ruta, reps[mes] = ultimo_reporte(mes)
        shutil.copy(ruta, destino / f"{mes}_monitoring_report.json")

    lista = lambda xs: ", ".join(xs) or "-"
    out = ["# Resultados del monitoreo p7-p10", "", "## Semaforo por mes", "",
           "| Mes | Clientes | PSI score | Var. alta / moderada | Datos | Calidad predictiva | Tecnologica | General |",
           "|---|---:|---:|---|---|---|---|---|"]
    for mes, r in reps.items():
        n = [v["nivel"] for v in r["variables_predictoras"].values()]
        s = r["semaforo"]
        out.append(f"| {mes} | {r['filas_actuales']} | {r['probabilidad']['psi']:.4f} | {n.count('alto')} / {n.count('moderado')} "
                   f"| {s['datos']} | {s['calidad_predictiva']} | {s['tecnologica']} | {r['estado_general']} |")
    out += ["", "## Extra: PSI frente a Kolmogorov-Smirnov (variables numericas)", "",
            "| Mes | Alertan ambas | Solo PSI | Solo KS |", "|---|---|---|---|"]
    for mes, r in reps.items():
        c = r["ks"].get("comparacion", {})
        out.append(f"| {mes} | {lista(c.get('ambas', []))} | {lista(c.get('solo_psi', []))} | {lista(c.get('solo_ks', []))} |")
    out += ["", "## Extra: etapa en la que aparece el drift", "",
            "| Mes | Entrada y preprocesada | Solo entrada | Solo preprocesada |", "|---|---|---|---|"]
    for mes, r in reps.items():
        e = r["datos_preprocesados"].get("etapa_del_drift", {})
        out.append(f"| {mes} | {lista(e.get('ambas', []))} | {lista(e.get('solo_entrada', []))} | {lista(e.get('solo_preprocesada', []))} |")
    out += ["", "## SHAP: contribucion y prioridad", "", "| Mes | PSI ponderado | Alertas prioritarias | Primeras 3 por peso x PSI |", "|---|---:|---|---|"]
    for mes, r in reps.items():
        x = r["explicabilidad"]
        if x.get("disponible"):
            out.append(f"| {mes} | {x['psi_ponderado']:.4f} | {lista(x['alertas_prioritarias'])} | {lista(x['ranking_ponderado'][:3])} |")
    sin_cortes = [c for c, v in reps["p7"]["variables_predictoras"].items() if len(v["distribucion_actual"]) == 2]
    out += ["", "## Revisar", "", f"Variables de entrada con un solo intervalo de valores (el PSI solo ve cambios en nulos): {lista(sin_cortes)}"]
    Path("docs/resultados_monitoreo.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()

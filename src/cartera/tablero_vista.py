"""Tablero final de la cartera: vista por niveles con análisis generado.

Lee los monitoreo_*.json de cada mes (ya validados por C3), arma los datos del tablero,
genera el análisis a partir de ellos y escribe un HTML autocontenido. No recalcula semáforos.

Uso: python -m src.cartera.tablero_vista
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from . import tablero
from .monitoreo import ACCIONES, PLAZOS

PLANTILLA = Path(__file__).with_name("plantilla_tablero.html")
CLAVES_MES = ("mes", "indicadores", "grupos", "negocio", "operativo", "diagnostico", "diagonales",
              "psi_variables", "migracion", "modelos", "d20")
CLAVES_UMBRAL = ("psi", "caida_auc_puntos", "ratio_oe", "relacion_dif_relativa", "orden_grupos_pct",
                 "mae_aumento_pct", "sesgo_relativo", "migracion_puntos", "negocio_caida_relativa",
                 "tiempo_ratio", "tendencia_meses", "aviso_relacion_target", "volumen")
NOMBRE = {"propension": "Propensión", "monto": "Monto", "fuga": "Fuga"}

# Qué vigilar y qué hacer según el diagnóstico cruzado del monitoreo (datos x desempeño real).
LECTURA = {
    "todo_en_orden": ("Sin alerta preventiva.", "Mantener el champion."),
    "data_drift_benigno": ("Challenger si el PSI ponderado pasa {psi_rojo} o el desempeño cae.",
                           "Mantener el champion y vigilar."),
    "concept_drift_temprano": ("Preparar el challenger antes de que el error o la caída pasen a urgente.",
                               "Entrenar un challenger de {modelo} con datos recientes."),
    "concept_drift": ("Gatillo del challenger activo.", "Entrenar el challenger, compararlo y decidir el reemplazo."),
    "sin_target": ("Vigilar migración y calibración hasta que madure el target.",
                   "Esperar el resultado real; evaluar un modelo de supervivencia como mejora."),
}


def _ult(meses):
    return meses[-1]


def _ind(rep, modelo, indicador):
    return [i for i in rep["indicadores"] if i["modelo"] == modelo and i["indicador"] == indicador
            and i.get("tipo") != "preventiva"]


def _evidencia(meses, modelo, caso):
    act = _ult(meses)
    mes = str(act["mes"]).upper()
    rel = [i for i in _ind(act, modelo, "relacion_target") if i["estado"] == "rojo"]
    con_rel = sum(1 for r in meses if any(i["estado"] == "rojo" for i in _ind(r, modelo, "relacion_target")))
    psi = sorted((v for v in act.get("psi_variables", []) if v["modelo"] == modelo), key=lambda v: -v["psi"])
    mae = next((i for i in _ind(act, modelo, "error_mae") if i.get("valor") is not None and i.get("referencia")), None)
    if caso == "sin_target":
        mig = next((i for i in _ind(act, modelo, "migracion") if i.get("valor") is not None), None)
        extra = f"; el score se mantiene en su bucket en {mig['valor']:.1f} %" if mig else ""
        return f"Sin target maduro en {mes}: el desempeño real no se puede medir{extra}."
    partes = []
    if caso == "data_drift_benigno" and psi:
        partes.append(f"Los datos cambiaron ({psi[0]['variable']}, PSI {psi[0]['psi']:.1f}) y el desempeño real se sostiene")
    elif caso == "todo_en_orden":
        partes.append(f"Sin drift de datos ni caída de desempeño en {mes}")
    elif caso == "concept_drift":
        caidas = [i["indicador"] for i in act["indicadores"] if i["modelo"] == modelo
                  and i["nivel"] == "performance" and i["estado"] == "rojo"]
        partes.append("El desempeño real cayó (" + ", ".join(sorted(set(caidas))) + ")" if caidas
                      else "El desempeño real cayó")
    if rel:
        nv = "variable" if len(rel) == 1 else "variables"
        partes.append(f"relación variable-target con alerta urgente en {len(rel)} {nv} ({con_rel} de {len(meses)} meses)")
    if mae and mae["estado"] != "verde":
        pct = 100 * (mae["valor"] / mae["referencia"] - 1)
        partes.append(f"MAE {pct:+.0f} % (S/ {mae['valor']:,.0f} vs {mae['referencia']:,.0f})")
    if not partes:
        return f"Sin hallazgos en {mes}."
    texto = "; ".join(partes)
    return texto[0].upper() + texto[1:] + "."


def construir_analisis(meses, umbrales):
    """Filas [hallazgo, evidencia, alerta preventiva, acción] a partir de los reportes mensuales."""
    act = _ult(meses)
    psi_rojo = (umbrales.get("psi") or {}).get("rojo", 0.25)
    filas = []
    for modelo in ("propension", "monto", "fuga"):
        d = act.get("diagnostico", {}).get(modelo)
        if not d:
            continue
        alerta, accion = LECTURA.get(d["caso"], LECTURA["todo_en_orden"])
        filas.append([NOMBRE[modelo], _evidencia(meses, modelo, d["caso"]),
                      alerta.format(psi_rojo=psi_rojo), accion.format(modelo=modelo)])
    vol = umbrales.get("volumen") or {}
    ref = vol.get("referencia_filas")
    if ref:
        flag = [(r["mes"], r["operativo"]["filas"]) for r in meses
                if r.get("operativo") and r["operativo"].get("filas") is not None
                and r["operativo"]["filas"] / ref < vol.get("ambar", 0.8)]
        if flag:
            mes, filas_mes = flag[-1]
            filas.append([f"Datos de {str(mes).upper()}",
                          f"Solo {filas_mes:,} filas ({100 * filas_mes / ref:.0f} % de la referencia); sus PSI altos "
                          "pueden venir de un mes incompleto.",
                          f"Volumen: vigilar bajo {100 * vol.get('ambar', 0.8):.0f} %, urgente bajo {100 * vol.get('rojo', 0.6):.0f} %.",
                          "Validar la carga antes de leerlo como drift."])
    return filas


def _adjuntar_d20(reportes, carpeta):
    """Agrega a cada mes la decisión de D20 (decision_d20_<mes>.json, Persona 1) si existe."""
    for rep in reportes:
        archivo = Path(carpeta) / f"decision_d20_{rep.get('mes')}.json"
        if "d20" not in rep and archivo.is_file():
            rep["d20"] = json.loads(archivo.read_text(encoding="utf-8"))
    return reportes


def construir_datos(reportes, cfg):
    umbrales_cfg = cfg["cartera_monitoreo"]
    umbrales = {k: umbrales_cfg[k] for k in CLAVES_UMBRAL if k in umbrales_cfg}
    meses = [{k: r[k] for k in CLAVES_MES if k in r} for r in reportes]
    return {"generado": date.today().isoformat(), "meses": meses, "umbrales": umbrales,
            "acciones": {k: list(v) for k, v in ACCIONES.items()}, "plazos": dict(PLAZOS),
            "analisis": construir_analisis(meses, umbrales)}


def generar_vista(cfg):
    """Escribe reports/tablero_cartera_vista.html (junto al tablero de la config) y devuelve su ruta."""
    entrada, salida = tablero._config(cfg)
    reportes = tablero._cargar(entrada)
    _adjuntar_d20(reportes, entrada)
    datos = construir_datos(reportes, cfg)
    carga = json.dumps(datos, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = PLANTILLA.read_text(encoding="utf-8")
    marca = "<!--DATOS-->"
    if marca not in html:
        raise ValueError("La plantilla del tablero no tiene la marca de datos")
    html = html.replace(marca, f"<script>window.__DATA__={carga}</script>", 1)
    ruta = salida.with_name(salida.stem + "_vista.html")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(html, encoding="utf-8")
    return ruta


if __name__ == "__main__":
    import yaml
    print(generar_vista(yaml.safe_load((tablero.ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))))

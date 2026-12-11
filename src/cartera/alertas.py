"""Alertas tempranas (C4) derivadas del reporte de monitoreo C3.

No recalcula indicadores ni umbrales: toma de ``monitoreo_<periodo>.json`` los indicadores en
ámbar o rojo (incluidas las alertas ``preventiva``) y los expone en un formato pensado para
quien debe actuar. Solo contiene agregados; nunca datos por cliente.
"""
import json
from pathlib import Path

from src.cartera import comun_io as io
from src.cartera.comun import contratos

# Los umbrales que usa el monitoreo C3 se leen de esta sección de la configuración.
FUENTE_CONFIG = "config/config.yaml#cartera_monitoreo"
SEVERIDAD = {"rojo": "alta", "ambar": "media"}
ORDEN = {"alta": 0, "media": 1}


def _motivo(i):
    if i["tipo"] == "preventiva":
        return f"Tendencia: {i['indicador']} empeora de forma sostenida y aún no está en rojo."
    valor, ref = i.get("valor"), i.get("referencia")
    detalle = f"valor {valor:.4g} vs referencia {ref:.4g}" if isinstance(valor, (int, float)) and isinstance(ref, (int, float)) else f"valor {valor}"
    return f"{i['indicador']} ({i['segmento']}) en {i['estado']}: {detalle}."


def derivar_alertas(rep, fuente=None):
    """Construye el documento C4 a partir de un reporte C3 ya validado."""
    contratos.validar_monitoreo(rep)
    alertas = []
    for i in rep["indicadores"]:
        if i["estado"] not in SEVERIDAD:
            continue
        alertas.append({
            "periodo": rep["mes"],
            "modelo": i["modelo"],
            "nivel": i["nivel"],
            "indicador": i["indicador"],
            "segmento": i["segmento"],
            "tipo": i["tipo"],
            "valor_observado": i.get("valor"),
            "referencia": i.get("referencia"),
            "umbral_aplicado": i.get("limite_rojo"),
            "severidad": SEVERIDAD[i["estado"]],
            "motivo": _motivo(i),
            "accion_recomendada": i["accion"],
            "fuente_config": FUENTE_CONFIG,
        })
    alertas.sort(key=lambda a: (ORDEN[a["severidad"]], a["modelo"], a["indicador"], a["segmento"]))
    doc = {"periodo": rep["mes"], "fuente": fuente or f"monitoreo_{rep['mes']}.json",
           "simulado": bool(rep.get("simulado", False)), "n_alertas": len(alertas),
           "resumen": {s: sum(a["severidad"] == s for a in alertas) for s in ORDEN},
           "alertas": alertas}
    contratos.validar_alertas(doc)
    return doc


def generar_alertas(cfg, mes):
    """Lee monitoreo_<mes>.json y escribe alertas_tempranas_<mes>.json en la misma carpeta."""
    carpeta = io.dir_monitoreo(cfg)
    origen = carpeta / f"monitoreo_{mes}.json"
    rep = json.loads(Path(origen).read_text(encoding="utf-8"))
    ruta = carpeta / f"alertas_tempranas_{mes}.json"
    io.guardar_json(ruta, derivar_alertas(rep, fuente=origen.name))
    return ruta

"""Proyecto Final · Persona 1 · política D20 evaluable sin efectos secundarios.

No entrena modelos, no registra runs y NO cambia aliases de MLflow.
La integración con el DAG de CT se implementa después de acordar la interfaz C4.
"""
from __future__ import annotations


def evaluar_gatillo(reporte: dict, cfg: dict) -> dict:
    """Evalúa gatillos a partir del reporte C3 de un mes.

    Reglas: target directo disponible y principal rojo, o dos clases distintas
    de indicadores DIRECTOS rojos. Alertas preventivas/tempranas no bastan.
    """
    politica = cfg["cartera_challenger"]
    regla = politica["disparador"]
    resultados = {}
    for modelo, principal in regla["principales"].items():
        directos = [i for i in reporte.get("indicadores", [])
                    if i.get("modelo") == modelo and i.get("nivel") == "performance"
                    and i.get("tipo") == "directo"]
        observables = [i for i in directos if i.get("estado") != "sin_dato"
                        and i.get("valor") is not None]
        hay_target = bool(observables)
        rojos = sorted({i["indicador"] for i in observables if i.get("estado") == "rojo"})
        principal_rojo = bool(regla["principal_rojo"] and principal in rojos)
        dos_rojos = len(rojos) >= int(regla["senales_directas_rojas_distintas"])
        activado = bool(politica["habilitado"] and (principal_rojo or dos_rojos)
                        and (hay_target or not regla["requerir_target_maduro"]))
        resultados[modelo] = {
            "modelo": modelo,
            "mes": reporte.get("mes"),
            "gatillo_activado": activado,
            "target_maduro": hay_target,
            "indicadores_rojos": rojos,
            "motivo": ("indicador_principal_rojo" if principal_rojo else
                       "dos_senales_directas_rojas" if dos_rojos else
                       "target_pendiente" if not hay_target else "sin_gatillo"),
            "decision": "entrenar_challenger" if activado else "mantener_seguimiento",
            "estado_ejecucion": "no_ejecutado",
        }
    return {"mes": reporte.get("mes"), "resultados": resultados}

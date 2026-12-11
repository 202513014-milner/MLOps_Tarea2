"""Proyecto Final D21: comparación sin efectos secundarios.

No modifica alias en MLflow ni ejecuta entrenamiento. Recibe métricas OOT
comparables para champion y challenger y evalúa las reglas de config.yaml.
"""
from __future__ import annotations

import math
from typing import Any


def _numero(fila: dict, campo: str) -> float:
    valor = fila.get(campo)
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
        raise ValueError(f"Métrica '{campo}' ausente o inválida")
    return float(valor)


def _cortes_comparables(champion: dict, challenger: dict) -> tuple[list[str], dict, dict]:
    a, b = champion.get("periodos"), challenger.get("periodos")
    if not isinstance(a, list) or not isinstance(b, list) or not a or not b:
        raise ValueError("Se necesitan períodos OOT en ambos modelos")
    try:
        ca = {str(f["mes"]): f for f in a}
        cb = {str(f["mes"]): f for f in b}
    except (KeyError, TypeError) as exc:
        raise ValueError("Cada período debe tener campo 'mes'") from exc
    if len(ca) != len(a) or len(cb) != len(b) or set(ca) != set(cb):
        raise ValueError("Los dos modelos deben evaluarse en exactamente los mismos períodos OOT")
    meses = sorted(ca)
    for mes in meses:
        na, nb = ca[mes].get("n"), cb[mes].get("n")
        if na is None or nb is None or na != nb or not isinstance(na, int) or isinstance(na, bool) or na <= 0:
            raise ValueError(f"Poblaciones de evaluación no comparables en {mes}; se requiere n idéntico y positivo")
        ha, hb = ca[mes].get("cohorte_hash"), cb[mes].get("cohorte_hash")
        if not isinstance(ha, str) or not isinstance(hb, str):
            raise ValueError(f"Huella de cohorte ausente o invalida en {mes}")
        if len(ha) != 64 or len(hb) != 64 or any(c not in "0123456789abcdef" for c in ha + hb):
            raise ValueError(f"Formato SHA-256 invalido en {mes}")
        if ha != hb:
            raise ValueError(f"Cohortes diferentes en {mes}: las huellas no coinciden")
        if ca[mes].get("evaluacion_oot") is not True or cb[mes].get("evaluacion_oot") is not True:
            raise ValueError(f"El período {mes} no está marcado como evaluación fuera de entrenamiento")
        if ca[mes].get("target_maduro") is not True or cb[mes].get("target_maduro") is not True:
            raise ValueError(f"Target no maduro en {mes}")
    return meses, ca, cb


def comparar_challenger(
    modelo: str, champion: dict, challenger: dict, cfg: dict, *,
    metadatos: dict | None = None,
) -> dict[str, Any]:
    """Decisión técnica D21; 'pendiente_aprobacion' NO promociona el alias.

    Cada entrada incluye version, run_id, y periodos con mes, n, evaluacion_oot,
    target_maduro y las métricas aplicables. Se exige misma población al menos
    por tamaño; la igualdad de IDs/llaves debe verificarse aguas arriba.
    """
    politicas = cfg["cartera_challenger"]
    if modelo not in politicas["aceptacion"]:
        raise ValueError(f"Modelo no admitido: {modelo}")
    for nombre, valor in (("champion", champion), ("challenger", challenger)):
        if not valor.get("version") or not valor.get("run_id"):
            raise ValueError(f"Faltan version y run_id de {nombre}")
    if str(champion["version"]) == str(challenger["version"]):
        raise ValueError("Champion y challenger deben ser versiones diferentes")
    meses, ca, cb = _cortes_comparables(champion, challenger)
    pol = politicas["aceptacion"][modelo]
    evidencias = []
    cumple = True
    if modelo == "propension":
        minimo = int(pol["periodos_oot"])
        if len(meses) < minimo:
            raise ValueError(f"Propensión requiere al menos {minimo} períodos OOT comparables")
        for mes in meses:
            a, b = _numero(ca[mes], "auc"), _numero(cb[mes], "auc")
            oe = _numero(cb[mes], "oe")
            mejora = b - a
            bien = (mejora > float(pol["mejora_auc_estricta"]) and
                    float(pol["ratio_oe_min"]) <= oe <= float(pol["ratio_oe_max"]))
            cumple = cumple and bien
            evidencias.append({"mes": mes, "auc_champion": a, "auc_challenger": b,
                               "mejora_auc": round(mejora, 6), "oe_challenger": oe,
                               "cumple": bien})
    elif modelo == "monto":
        suma_error_a, suma_error_b, suma_n = 0.0, 0.0, 0
        for mes in meses:
            a, b = _numero(ca[mes], "mae"), _numero(cb[mes], "mae")
            if a <= 0 or b < 0:
                raise ValueError("MAE fuera de rango")
            n = ca[mes]["n"]
            suma_error_a += a*n
            suma_error_b += b*n
            suma_n += n
            evidencias.append({"mes": mes, "mae_champion": a, "mae_challenger": b, "n": n})
        mae_a, mae_b = suma_error_a/suma_n, suma_error_b/suma_n
        mejora = 100*(mae_a-mae_b)/mae_a
        cumple = mejora >= float(pol["reduccion_mae_min_pct"])
        evidencias.append({"resumen": "ponderado_por_clientes", "mae_champion": round(mae_a, 4),
                           "mae_challenger": round(mae_b, 4), "reduccion_pct": round(mejora, 4),
                           "cumple": cumple})
    else:  # fuga
        margen = pol.get("mejora_minima_negocio")
        if margen is None:
            return _respuesta(modelo, meses, champion, challenger, False, "politica_incompleta",
                              [{"detalle": "Definir mejora_minima_negocio antes de aceptar fuga"}], metadatos)
        if len(meses) < 1:
            raise ValueError("Fuga requiere al menos un período maduro")
        for mes in meses:
            a, b = _numero(ca[mes], "captura_interes"), _numero(cb[mes], "captura_interes")
            auc_a, auc_b = _numero(ca[mes], "auc"), _numero(cb[mes], "auc")
            oe_b = _numero(cb[mes], "oe")
            mejora = b - a
            bien = (mejora >= float(margen) and auc_b >= auc_a and
                    float(pol.get("ratio_oe_min", 0.8)) <= oe_b <= float(pol.get("ratio_oe_max", 1.2)))
            cumple = cumple and bien
            evidencias.append({"mes": mes, "captura_champion": a, "captura_challenger": b,
                               "mejora_captura": round(mejora, 6), "auc_champion": auc_a,
                               "auc_challenger": auc_b, "oe_challenger": oe_b, "cumple": bien})
    return _respuesta(modelo, meses, champion, challenger, cumple,
                      "criterios_cumplidos" if cumple else "criterios_no_cumplidos", evidencias, metadatos)


def _respuesta(modelo, meses, champion, challenger, cumple, motivo, evidencias, meta):
    return {"modelo": modelo, "periodos_oot": meses,
            "champion_version": str(champion["version"]), "champion_run_id": champion["run_id"],
            "challenger_version": str(challenger["version"]), "challenger_run_id": challenger["run_id"],
            "criterios_cumplidos": cumple,
            "decision": "pendiente_aprobacion" if cumple else "rechazado",
            "estado_aprobacion": "pendiente" if cumple else "no_aplica",
            "alias_champion_modificado": False, "motivo": motivo,
            "evidencias": evidencias, "metadatos": meta or {}}

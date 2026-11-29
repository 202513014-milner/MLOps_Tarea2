"""Semaforo tecnologico y extras de la P3: Kolmogorov-Smirnov y drift en variables preprocesadas."""
import json

import numpy as np
import pandas as pd

from src.drift import (ajustar_referencia_categorica, ajustar_referencia_numerica,
                       comparar_con_referencia, nivel_alerta)
from src.explicabilidad import _columnas_salida

ORDEN = {"estable": 0, "moderado": 1, "alto": 2}


def _mayor(niveles):
    """Nivel mas severo."""
    return max(niveles, key=ORDEN.get) if niveles else "estable"


def _clasificar(valor, umbral):
    """Semaforo de `valor` con {'warn', 'alarm'}."""
    return nivel_alerta(valor, moderado=float(umbral["warn"]), alto=float(umbral["alarm"]))


def semaforo_tecnico(cfg, logs, fechas, ruta_base, mes):
    """Semaforo de tiempo, RAM, CPU y rango de fechas.

    Tiempo y RAM se comparan con la linea base (primer mes monitoreado, guardada en `ruta_base`).
    CPU: nucleos equivalentes usados / nucleos logicos disponibles.
    """
    t = cfg.get("monitoring", {}).get("tecnologica", {})
    detalle, niveles = {}, {}
    n = int(pd.Series(fechas).nunique())
    niveles["rango_fechas"] = "estable" if n == 1 else "alto"
    detalle["periodos_distintos"] = n
    if logs:
        actual = {"tiempo_total_seg": float(sum(v.get("wall_seconds", 0) for v in logs.values())),
                  "ram_rss_mb_max": float(max(v.get("ram_rss_mb_max", 0) for v in logs.values()))}
        primero = cfg["inference"]["months"][0]
        if ruta_base.exists():
            base = json.loads(ruta_base.read_text(encoding="utf-8"))
        else:
            base = {"mes": mes, **actual}
            if mes == primero:
                ruta_base.write_text(json.dumps(base, indent=1), encoding="utf-8")
        for clave, nombre, defecto in (("tiempo_total_seg", "tiempo", {"warn": 1.5, "alarm": 2.0}),
                                       ("ram_rss_mb_max", "ram", {"warn": 1.5, "alarm": 2.0})):
            razon = actual[clave] / base[clave] if base.get(clave) else 1.0
            detalle[clave], detalle[f"razon_{nombre}_vs_base"] = actual[clave], razon
            niveles[nombre] = _clasificar(razon, t.get(f"{nombre}_ratio", defecto))
        uso = [v.get("cpu_cores_equiv_max", 0) / v["cpu_cores_logical"] for v in logs.values() if v.get("cpu_cores_logical")]
        if uso:
            detalle["cpu_fraccion_max"] = float(max(uso))
            niveles["cpu"] = _clasificar(max(uso), t.get("cpu_fraction", {"warn": 0.70, "alarm": 0.90}))
        detalle["linea_base_mes"] = base["mes"]
    return detalle, niveles


def prueba_ks(referencia, actual, ref_prob, prob, variables, umbral):
    """KS de dos muestras (estadistico D) para variables numericas y el score, comparado con la alerta PSI.

    Se clasifica con D y no con el p-valor: con cientos de miles de filas casi todo seria significativo.
    Los nulos quedan fuera de KS (PSI si los cuenta). Es informativo.
    """
    from scipy.stats import ks_2samp

    def ks(a, b):
        a = pd.to_numeric(pd.Series(a), errors="coerce").dropna().to_numpy(dtype=float)
        b = pd.to_numeric(pd.Series(b), errors="coerce").dropna().to_numpy(dtype=float)
        if not len(a) or not len(b):
            return None
        d = float(ks_2samp(a, b, method="asymp").statistic)
        return {"ks": d, "nivel_ks": _clasificar(d, umbral)}

    out = {}
    for c, v in variables.items():
        if pd.api.types.is_numeric_dtype(referencia[c]):
            r = ks(referencia[c], actual[c])
            if r:
                out[c] = {**r, "psi": v["psi"], "nivel_psi": v["nivel_psi"]}
    alerta = lambda clave: {c for c, x in out.items() if x[clave] != "estable"}
    p, k = alerta("nivel_psi"), alerta("nivel_ks")
    return {"umbral": umbral, "variables": out, "score": ks(ref_prob, prob),
            "comparacion": {"ambas": sorted(p & k), "solo_psi": sorted(p - k), "solo_ks": sorted(k - p)}}


def _transformar(champion, X):
    """Matriz preprocesada del campeon (solo transform) y variable original de cada columna."""
    prep = champion.named_steps["preprocessing"]
    m = prep.transform(X)
    m = m.toarray() if hasattr(m, "toarray") else np.asarray(m)
    return m, _columnas_salida(prep)


def perfiles_preprocesados(champion, X_ref, bins, max_categorias):
    """Perfiles de referencia de cada columna transformada; None si el preprocesador no es el esperado."""
    if not hasattr(champion.named_steps["preprocessing"], "transformers_"):
        return None
    m, origen = _transformar(champion, X_ref)
    perfiles = []
    for i, variable in enumerate(origen):
        col = pd.Series(m[:, i])
        # Dummies y columnas discretas se tratan como categorias: por cuantiles quedarian sin cortes.
        if col.nunique() <= max_categorias:
            perfil = ajustar_referencia_categorica(col.round(6).astype(str), max_categorias)
        else:
            perfil = ajustar_referencia_numerica(col, bins)
        perfiles.append({"variable": variable, **perfil})
    return perfiles


def drift_preprocesado(champion, X_mes, perfiles, variables, epsilon, u_psi):
    """PSI por variable despues del preprocesamiento y en que etapa aparece el drift."""
    if not perfiles:
        return {"disponible": False}
    m, _ = _transformar(champion, X_mes)
    psi = {}
    for i, p in enumerate(perfiles):
        col = pd.Series(m[:, i])
        valores = col.round(6).astype(str) if p["tipo"] == "categorica" else col
        r = comparar_con_referencia(p, valores, epsilon=epsilon)
        psi[p["variable"]] = max(psi.get(p["variable"], 0.0), r["psi"])
    detalle, etapas = {}, {"ambas": [], "solo_entrada": [], "solo_preprocesada": []}
    for c, valor in psi.items():
        nivel = _clasificar(valor, u_psi)
        detalle[c] = {"psi_entrada": variables[c]["psi"], "psi_preprocesada": valor, "nivel_preprocesada": nivel}
        a, b = variables[c]["nivel_psi"] != "estable", nivel != "estable"
        if a or b:
            etapas["ambas" if a and b else "solo_entrada" if a else "solo_preprocesada"].append(c)
    return {"disponible": True, "variables": detalle, "etapa_del_drift": etapas}

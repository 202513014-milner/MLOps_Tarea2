"""Monitoreo de la inferencia mensual (P3): datos, calidad predictiva sin target y tecnologico.

Secuencia: referencia -> estado actual -> metrica -> alerta -> plan de accion. No reentrena el campeon.
Los cortes de la referencia se guardan una vez como artefacto (`referencia_cortes.json`) y todos los
meses se miden con los mismos cortes.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.drift import (
    ajustar_referencia_categorica,
    ajustar_referencia_numerica,
    comparar_con_referencia,
    conteos_por_cortes,
    cortes_cuantiles,
    matriz_transicion,
    nivel_alerta,
    psi_kl,
)
from src.explicabilidad import importancia_shap, resumen_shap
from src.monitoring_extras import drift_preprocesado, perfiles_preprocesados, prueba_ks, semaforo_tecnico
from src.tracking import run_rastreado

ORDEN = {"estable": 0, "moderado": 1, "alto": 2}


def _nivel_mayor(niveles):
    """Devuelve el nivel de alerta mas severo de una lista."""
    return max(niveles, key=lambda n: ORDEN[n]) if niveles else "estable"


def _nivel(valor, umbral):
    """Clasifica `valor` con el umbral {'warn', 'alarm'} de config.yaml."""
    return nivel_alerta(valor, moderado=float(umbral["warn"]), alto=float(umbral["alarm"]))


def _perfil(valores, bins, max_categorias):
    """Perfil de referencia numerico o categorico segun el tipo de la variable."""
    if pd.api.types.is_numeric_dtype(valores) and not pd.api.types.is_bool_dtype(valores):
        return ajustar_referencia_numerica(valores, bins=bins)
    return ajustar_referencia_categorica(valores, max_categorias=max_categorias)


def _leer_referencia(cfg, archivos):
    """Lee y concatena los CSV de referencia sin la columna target."""
    partes = []
    for nombre in archivos:
        ruta = Path(cfg["input_dir"]) / nombre
        if not ruta.exists():
            raise FileNotFoundError(f"No existe el archivo de referencia: {ruta}")
        # El id se lee como texto, igual que en la inferencia, para que el cruce de la transicion coincida.
        partes.append(pd.read_csv(ruta, sep=cfg.get("csv_sep", ","), encoding=cfg.get("csv_encoding", "utf-8"),
                                  dtype={cfg["inference"]["id_col"]: "string"}, low_memory=False))
    return pd.concat(partes, ignore_index=True).drop(columns=[cfg.get("target_col", "target")], errors="ignore")


def _probabilidades(champion, X):
    """Probabilidades del campeon sobre X (solo predict_proba; nunca fit)."""
    m = champion.named_steps["preprocessing"].transform(X)
    m = m.toarray() if hasattr(m, "toarray") else np.asarray(m)
    return champion.named_steps["model"].predict_proba(m)[:, 1]


def _tlv(df, prob, cfg):
    """Puntuacion TLV de `df` con la regla de la Seccion 5."""
    from src.posprocessing import puntuar
    return puntuar(df, prob, cfg)["puntuacion_tlv"].to_numpy()


def _grupo_con_cortes(tlv, cortes):
    """Grupo de ejecucion 1..10 usando cortes fijos de la referencia (1 = mayor puntuacion)."""
    return 10 - np.minimum(np.searchsorted(np.asarray(cortes), tlv, side="right"), 9)


def _huella(cfg, columnas):
    """Hash de lo que define los cortes; si cambia, el artefacto de referencia se recalcula."""
    m = cfg.get("monitoring", {})
    datos = {"files": m.get("reference_files"), "bins": m.get("bins"), "cats": m.get("max_categories"),
             "score_bins": m.get("score_bins", 10), "dist_ge": cfg["postprocessing"]["dist_ge"], "cols": columnas,
             "shap": m.get("shap"), "pre": m.get("preprocesadas"), "seed": cfg.get("random_seed", 42)}
    return hashlib.sha256(json.dumps(datos, sort_keys=True).encode()).hexdigest()[:12]


def _shap(cfg, champion, X):
    """Importancia SHAP de X segun config; None si esta desactivado o no aplica."""
    s = cfg.get("monitoring", {}).get("shap", {})
    if not s.get("enabled", False):
        return None
    return importancia_shap(champion, X, s.get("sample_size", 5000), cfg.get("random_seed", 42))


def _construir_referencia(cfg, champion, columnas):
    """Calcula perfiles por variable, cortes de deciles del score y cortes TLV; devuelve (artefacto, ref_df, ref_prob)."""
    m = cfg.get("monitoring", {})
    archivos = m.get("reference_files", ["p6_extrac.csv"])
    ref = _leer_referencia(cfg, archivos)
    faltan = [c for c in columnas if c not in ref.columns]
    if faltan:
        raise ValueError("Faltan predictores en los CSV de referencia: " + ", ".join(faltan))
    bins, maxc = int(m.get("bins", 10)), int(m.get("max_categories", 20))
    prob = _probabilidades(champion, ref[columnas])
    nb = int(m.get("score_bins", 10))
    cortes_score = cortes_cuantiles(prob, np.linspace(0, 1, nb + 1)[1:-1])
    tlv = _tlv(ref, prob, cfg)
    cortes_tlv = cortes_cuantiles(tlv, cfg["postprocessing"]["dist_ge"][1:-1])
    art = {
        "huella": _huella(cfg, columnas),
        "creado_utc": datetime.now(timezone.utc).isoformat(),
        "archivos_referencia": archivos,
        "filas_referencia": int(len(ref)),
        "variables": {c: _perfil(ref[c], bins, maxc) for c in columnas},
        "shap": _shap(cfg, champion, ref[columnas]),
        "preprocesadas": perfiles_preprocesados(champion, ref[columnas], bins, maxc) if m.get("preprocesadas") else None,
        "score": {**ajustar_referencia_numerica(prob, bins=bins)},
        "score_cortes_decil": cortes_score,
        "score_dist_decil": conteos_por_cortes(prob, cortes_score).tolist(),
        "tlv_cortes": cortes_tlv,
        "grupos_dist": np.bincount(_grupo_con_cortes(tlv, cortes_tlv) - 1, minlength=10).tolist(),
    }
    return art, ref, prob


def _decil(prob, cortes):
    """Decil 0..9 del score segun los cortes de la referencia."""
    return np.minimum(np.searchsorted(np.asarray(cortes), np.asarray(prob), side="right"), len(cortes))


def _mes_previo(cfg, mes):
    """Mes anterior dentro de inference.months (None para el primero)."""
    meses = cfg["inference"]["months"]
    i = meses.index(mes)
    return meses[i - 1] if i > 0 else None


def _scores_previos(cfg, base_inferencia, mes_prev):
    """Lee los scores del mes previo (ultima corrida) o None si no existen."""
    cands = list((base_inferencia / mes_prev).glob("*/scores_clientes.csv"))
    if not cands:
        return None
    return pd.read_csv(max(cands, key=lambda p: p.stat().st_mtime), dtype={cfg["inference"]["id_col"]: "string"})


def _calcular(cfg, mes, key, inference_run_id):
    """Calcula todas las metricas del mes y arma el reporte (sin escribirlo)."""
    m = cfg.get("monitoring", {})
    idc, datec = cfg["inference"]["id_col"], cfg["inference"].get("date_col")
    base_inf = Path(cfg["output_dir"]) / cfg["inference"]["output_subdir"]
    carpeta = base_inf / mes / key
    ctx_f, datos_f, scores_f = carpeta / "inference_context.json", carpeta / "datos.pkl", carpeta / "scores_clientes.csv"
    faltantes = [str(p) for p in (ctx_f, datos_f, scores_f) if not p.exists()]
    if faltantes:
        raise FileNotFoundError("Faltan archivos de la inferencia: " + ", ".join(faltantes))
    contexto = json.loads(ctx_f.read_text(encoding="utf-8"))
    inference_run_id = inference_run_id or contexto.get("inference_run_id")
    if not inference_run_id:
        raise ValueError("No se encontró el inference_run_id de esta corrida.")
    datos = pd.read_pickle(datos_f)
    scores = pd.read_csv(scores_f, dtype={idc: "string"})
    if "prob" not in scores:
        raise ValueError("scores_clientes.csv debe contener la columna 'prob'.")

    eps = float(m.get("epsilon", 1e-6))
    u_psi, u_kl = m.get("psi", {"warn": 0.10, "alarm": 0.25}), m.get("kl", {"warn": 0.10, "alarm": 0.25})
    from src.inference import cargar_champion
    champion = cargar_champion(cfg)
    columnas = list(champion.feature_names_in_)
    faltan = [c for c in columnas if c not in datos.columns]
    if faltan:
        raise ValueError("Faltan predictores en datos.pkl: " + ", ".join(faltan))

    # --- referencia: artefacto con los cortes (se crea una vez y se reutiliza todos los meses) ---
    art_path = base_inf / m.get("reference_artifact", "referencia_cortes.json")
    mes_prev = _mes_previo(cfg, mes)
    art = json.loads(art_path.read_text(encoding="utf-8")) if art_path.exists() else None
    ref = ref_prob = None
    if art is None or art.get("huella") != _huella(cfg, columnas):
        art, ref, ref_prob = _construir_referencia(cfg, champion, columnas)
        art_path.write_text(json.dumps(art, ensure_ascii=False), encoding="utf-8")

    # --- 1) datos: PSI y KL por variable de entrada ---
    variables = {}
    for c in columnas:
        r = comparar_con_referencia(art["variables"][c], datos[c], epsilon=eps)
        r["nivel_psi"], r["nivel_kl"] = _nivel(r["psi"], u_psi), _nivel(r["kl"], u_kl)
        r["nivel"] = _nivel_mayor([r["nivel_psi"], r["nivel_kl"]])
        variables[c] = r
    nivel_datos = _nivel_mayor([v["nivel"] for v in variables.values()])

    # --- 2) calidad predictiva sin target: score, deciles, grupos, transicion ---
    prob_mes = scores["prob"].to_numpy(dtype=float)
    r_prob = comparar_con_referencia(art["score"], prob_mes, epsilon=eps)
    r_prob["nivel_psi"], r_prob["nivel_kl"] = _nivel(r_prob["psi"], u_psi), _nivel(r_prob["kl"], u_kl)
    r_prob["nivel"] = _nivel_mayor([r_prob["nivel_psi"], r_prob["nivel_kl"]])

    cortes_s = art["score_cortes_decil"]
    dec_mes = conteos_por_cortes(prob_mes, cortes_s)
    psi_dec, kl_dec = psi_kl(art["score_dist_decil"], dec_mes, eps)

    tlv_mes = _tlv(datos, prob_mes, cfg)  # datos y scores comparten orden de filas
    grp_mes = np.bincount(_grupo_con_cortes(tlv_mes, art["tlv_cortes"]) - 1, minlength=10)
    psi_grp, kl_grp = psi_kl(art["grupos_dist"], grp_mes, eps)
    nivel_grp = _nivel_mayor([_nivel(psi_grp, u_psi), _nivel(kl_grp, u_kl)])

    if mes_prev is None:  # p7: el mes previo es el ultimo de la referencia
        if ref is None:
            ref = _leer_referencia(cfg, art["archivos_referencia"])
            ref_prob = _probabilidades(champion, ref[columnas])
        previo = pd.DataFrame({idc: ref[idc].astype("string"), "prob": ref_prob})
        origen_previo = "referencia"
    else:
        previo, origen_previo = _scores_previos(cfg, base_inf, mes_prev), mes_prev
    if previo is not None:
        unidos = previo.drop_duplicates(idc).merge(scores.drop_duplicates(idc)[[idc, "prob"]], on=idc, suffixes=("_prev", "_act"))
        transicion = matriz_transicion(_decil(unidos["prob_prev"], cortes_s), _decil(unidos["prob_act"], cortes_s))
        transicion["mes_previo"] = origen_previo
    else:
        transicion = {"mes_previo": origen_previo, "matriz": None, "nota": "no hay scores del mes previo"}

    nivel_dec = _nivel_mayor([_nivel(psi_dec, u_psi), _nivel(kl_dec, u_kl)])
    nivel_pred = _nivel_mayor([r_prob["nivel"], nivel_dec, nivel_grp])

    # --- extras (informativos): KS junto al PSI y drift en variables preprocesadas ---
    ks = {"disponible": False}
    if m.get("ks"):
        if ref is None:
            ref = _leer_referencia(cfg, art["archivos_referencia"])
            ref_prob = _probabilidades(champion, ref[columnas])
        ks = {"disponible": True, **prueba_ks(ref, datos, ref_prob, prob_mes, variables, m["ks"])}
    preprocesadas = (drift_preprocesado(champion, datos[columnas], art.get("preprocesadas"), variables, eps, u_psi)
                     if m.get("preprocesadas") else {"disponible": False})

    # --- explicabilidad: que variables en alerta pesan mas en el modelo (informativo) ---
    s_cfg = m.get("shap", {})
    explicabilidad = (resumen_shap(art.get("shap"), _shap(cfg, champion, datos[columnas]), variables, s_cfg.get("top", 10))
                      if s_cfg.get("enabled", False) else {"disponible": False, "motivo": "desactivado en config.yaml"})

    if explicabilidad["disponible"]:
        explicabilidad["nivel_ponderado"] = _nivel(explicabilidad["psi_ponderado"], u_psi)

    # --- 3) tecnologica: llegada de datos, tiempos, CPU y RAM ---
    filas, filas_ref = int(len(datos)), int(art["filas_referencia"])
    desv = abs(filas / filas_ref - 1)
    u_vol = m.get("volume_deviation", {"warn": 0.25, "alarm": 0.50})
    logs_f = carpeta / "compute_logs.json"
    logs = json.loads(logs_f.read_text(encoding="utf-8")) if logs_f.exists() else {}
    fechas = datos[datec].astype(str) if datec in datos else pd.Series(dtype=str)
    tecnologica = {
        "filas": filas, "filas_referencia": filas_ref, "desviacion_volumen_vs_referencia": float(desv),
        "p_fecinformacion_min": fechas.min() if len(fechas) else None,
        "p_fecinformacion_max": fechas.max() if len(fechas) else None,
        "fecha_proceso_utc": datetime.now(timezone.utc).isoformat(),
        "tiempos_tareas_seg": {t: v.get("wall_seconds") for t, v in logs.items()},
        "cpu_cores_equiv_max": max((v.get("cpu_cores_equiv_max", 0) for v in logs.values()), default=None),
        "ram_rss_mb_max": max((v.get("ram_rss_mb_max", 0) for v in logs.values()), default=None),
        "compute_logs_disponibles": bool(logs),
    }
    detalle_tec, niveles_tec = semaforo_tecnico(cfg, logs, fechas, base_inf / "linea_base_tecnica.json", mes)
    niveles_tec["volumen"] = _nivel(desv, u_vol)
    niveles_tec["logs"] = "estable" if logs else "moderado"
    nivel_tec = _nivel_mayor(list(niveles_tec.values()))
    tecnologica.update(detalle_tec)
    tecnologica["niveles"], tecnologica["nivel"] = niveles_tec, nivel_tec

    semaforo = {"datos": nivel_datos, "calidad_predictiva": nivel_pred, "tecnologica": nivel_tec}
    estado = _nivel_mayor(list(semaforo.values()))
    plan = m.get("plan_accion", {}).get(estado, "Sin plan definido en config.yaml.")

    reporte = {
        "mes": mes, "key": key, "fecha_monitoreo_utc": datetime.now(timezone.utc).isoformat(),
        "estado_general": estado, "semaforo": semaforo, "plan_accion": plan, "reentrena_modelo": False,
        "model_name": contexto.get("model_name"), "model_version": contexto.get("model_version"),
        "inference_run_id": inference_run_id,
        "referencias": art["archivos_referencia"], "filas_referencia": filas_ref, "filas_actuales": filas,
        "variables_predictoras": variables,
        "probabilidad": r_prob,
        "calidad_predictiva": {
            "deciles": {"referencia": art["score_dist_decil"], "actual": dec_mes.tolist(), "psi": psi_dec, "kl": kl_dec,
                        "nivel": nivel_dec},
            "grupos_ejec_tlv": {"referencia": art["grupos_dist"], "actual": grp_mes.tolist(), "psi": psi_grp, "kl": kl_grp,
                                "nivel": nivel_grp, "nota": "grupos 1..10 con cortes TLV fijos de la referencia"},
            "transicion_deciles": transicion,
        },
        "tecnologica": tecnologica,
        "explicabilidad": explicabilidad,
        "ks": ks,
        "datos_preprocesados": preprocesadas,
    }
    return reporte, carpeta, art_path, contexto, datos


def monitorear_desde_contexto(cfg, mes, key, inference_run_id=None):
    """Lee los artefactos de inferencia, calcula el monitoreo de las tres dimensiones y lo registra en MLflow."""
    reporte, carpeta, art_path, contexto, datos = _calcular(cfg, mes, key, inference_run_id)
    inference_run_id = reporte["inference_run_id"]
    ruta = carpeta / "monitoring_report.json"
    ruta.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")

    import mlflow
    from mlflow.tracking import MlflowClient

    v, cp, tec = reporte["variables_predictoras"], reporte["calidad_predictiva"], reporte["tecnologica"]
    metricas = {
        "psi_prob": reporte["probabilidad"]["psi"], "kl_prob": reporte["probabilidad"]["kl"], "psi_deciles": cp["deciles"]["psi"],
        "psi_grupos": cp["grupos_ejec_tlv"]["psi"], "filas_actuales": float(len(datos)),
        "variables_altas": float(sum(x["nivel"] == "alto" for x in v.values())),
        "variables_moderadas": float(sum(x["nivel"] == "moderado" for x in v.values())),
        "desviacion_volumen": tec["desviacion_volumen_vs_referencia"],
    }
    metricas["kl_deciles"], metricas["kl_grupos"] = cp["deciles"]["kl"], cp["grupos_ejec_tlv"]["kl"]
    for nombre, x in v.items():  # datos: PSI y KL de cada variable
        metricas[f"psi_var.{nombre}"], metricas[f"kl_var.{nombre}"] = x["psi"], x["kl"]
    if reporte["explicabilidad"]["disponible"]:
        metricas["psi_ponderado_shap"] = reporte["explicabilidad"]["psi_ponderado"]
    for nombre, x in reporte["explicabilidad"].get("variables", {}).items():
        metricas[f"shap_var.{nombre}"] = x["shap_mes"]
    if reporte["ks"]["disponible"]:
        for nombre, x in reporte["ks"]["variables"].items():
            metricas[f"ks_var.{nombre}"] = x["ks"]
        if reporte["ks"]["score"]:
            metricas["ks_prob"] = reporte["ks"]["score"]["ks"]
    for nombre, x in reporte["datos_preprocesados"].get("variables", {}).items():
        metricas[f"psi_pre.{nombre}"] = x["psi_preprocesada"]
    for nombre in ("tiempo_total_seg", "cpu_fraccion_max"):
        if tec.get(nombre) is not None:
            metricas[nombre] = tec[nombre]
    for tarea, seg in tec["tiempos_tareas_seg"].items():  # tecnologica: tiempos, CPU y RAM
        if seg is not None:
            metricas[f"tiempo_seg.{tarea}"] = seg
    for nombre in ("cpu_cores_equiv_max", "ram_rss_mb_max"):
        if tec[nombre] is not None:
            metricas[nombre] = tec[nombre]
    if cp["transicion_deciles"].get("persistencia_diagonal") is not None:
        metricas["persistencia_diagonal"] = cp["transicion_deciles"]["persistencia_diagonal"]
    tags = {
        "mes": mes, "inference_run_id": str(inference_run_id), "estado_general": reporte["estado_general"],
        "nivel_datos": reporte["semaforo"]["datos"], "nivel_calidad_predictiva": reporte["semaforo"]["calidad_predictiva"],
        "nivel_tecnologica": reporte["semaforo"]["tecnologica"],
        "model_version": str(contexto.get("model_version", "desconocida")), "reentrena_modelo": "false",
    }
    with run_rastreado(cfg, etapa="monitoring", run_key=key, data_hash=contexto.get("data_hash"), tags_extra=tags) as run:
        monitoring_run_id = run.info.run_id
        mlflow.set_tags(tags)  # si el run se reutiliza, actualiza el semaforo
        mlflow.log_metrics(metricas)
        mlflow.log_artifact(str(ruta), artifact_path="monitoring")
        mlflow.log_artifact(str(art_path), artifact_path="monitoring")

    MlflowClient().set_tag(inference_run_id, "monitoring_run_id", monitoring_run_id)
    return {"mes": mes, "key": key, "estado_general": reporte["estado_general"],
            "monitoring_run_id": monitoring_run_id, "reporte": str(ruta)}

"""Integrante 2. Monitoreo mensual de la cartera (contrato C3) y alerta preventiva (extra).

Uso: python -m src.cartera.monitoreo --mes todos      (los meses deben correr en orden)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cartera import comun_io as io
from src.cartera import inferencia, metricas as mt
from src.cartera.comun import contratos, datos

# Runbook: indicador -> (acción en ámbar, acción en rojo). Ver docs/decisiones_diseno.md
ACCIONES = {
    "psi_score": ('Revisar qué variables cambiaron.',
                  'Revisar también desempeño y calibración si ya hay resultado; no reentrenar solo por esto.'),
    "psi_ponderado": ('Revisar las variables que más aportan.',
                      'Revisar fuente, nulos y definiciones; si es error de datos, corregir y repetir el mes.'),
    "psi_variable": ('Revisar la variable y vigilarla.',
                     'Revisar fuente, nulos y definición; si es error de datos, corregir y repetir el mes.'),
    "migracion": ('Identificar qué buckets cambiaron.',
                  'Validar la campaña antes de ejecutarla.'),
    "caida_auc": ('Revisar calibración y variable-target.',
                  'Preparar challenger.'),
    "error_mae": ('Revisar el error por tramo de monto.',
                  'Preparar challenger de monto.'),
    "sesgo_monto": ('Vigilar la dirección del sesgo.',
                    'Revisar antes de usar la ganancia.'),
    "calibracion": ('Revisar el observado/esperado por decil.',
                    'Advertir que la ganancia puede estar sesgada y evaluar corrección.'),
    "relacion_target": ('',
                        'Analizar el tramo que cambió y confirmar que tenga suficientes casos.'),
    "orden_grupos": ('Contrastar con la ganancia real por grupo.',
                     'Revisar la priorización antes de la siguiente campaña.'),
    "ganancia_top20": ('Revisar la selección del 20 % superior.',
                       'Escalar al área comercial y revisar la selección.'),
    "llegada_datos": ('',
                      'Escalar al área de datos y no dar el mes por completo.'),
    "volumen": ('Verificar que la extracción del mes esté completa antes de usar los scores.',
                'No dar el mes por completo: escalar al área de datos y repetir la extracción.'),
    "duracion": ('Vigilar la siguiente corrida.',
                 'Revisar logs y recursos, corregir la causa y volver a medir.'),
}
PLAZOS = {"ambar": " Responsable: monitoreo; antes de la siguiente corrida.",
          "rojo": " Responsable: datos o modelo según la causa; en 2 días hábiles y antes de ejecutar una campaña afectada."}


def accion(indicador, estado):
    if estado not in PLAZOS:
        return ""
    texto = ACCIONES[indicador][0 if estado == "ambar" else 1]
    return texto + PLAZOS[estado] if texto else ""


def ind(modelo, nivel, indicador, valor, referencia, estado, gravedad=None, limite=None,
        segmento="total", tipo=None):
    tipo = tipo or ("directo" if nivel in ("performance", "negocio") else "temprana")
    return {"modelo": modelo, "nivel": nivel, "indicador": indicador, "segmento": segmento, "valor": valor,
            "referencia": referencia, "estado": estado, "tipo": tipo,
            "accion": accion(indicador, estado),
            "gravedad": gravedad, "limite_rojo": limite}


def por_umbral(modelo, nivel, indicador, valor, referencia, gravedad, umbral, **kw):
    return ind(modelo, nivel, indicador, valor, referencia, mt.estado(gravedad, umbral), gravedad,
               umbral["rojo"], **kw)


def _objetivo(df, cfg, modelo):
    """Filas con target maduro y su valor. Vacío si el target del mes aún no llega."""
    col = cfg["cartera"]["modelos"][modelo]["target"]
    if col not in df or (modelo != "propension" and "target" not in df):
        return df.iloc[0:0], pd.Series(dtype=float)
    filas = df if modelo == "propension" else df[df["target"] == 1]
    filas = filas.dropna(subset=[col])
    return filas, filas[col].astype(float)


def _real(df):
    """Ganancia real por cliente; NaN si cancela_3m de algún comprador aún no madura."""
    if not {"monto_aceptado", "cancela_3m", "target"} <= set(df) or df.loc[df.target == 1, "cancela_3m"].isna().any():
        return pd.Series(np.nan, index=df.index)
    return df["monto_aceptado"].fillna(0) * (1 - df["cancela_3m"].fillna(0)) * (df["target"] == 1)


def importancia_variables(cfg, modelo, nombre, muestra):
    """SHAP si el modelo es CatBoost (como en la P3); si no, permutación. Devuelve (pesos que suman 1, método)."""
    cm = cfg["cartera_monitoreo"]
    X = muestra[list(modelo.feature_names_in_)].reset_index(drop=True)
    base = getattr(modelo, "pipeline", modelo)  # fuga: SHAP del pipeline bajo el calibrador (no cambia el orden)
    if hasattr(base, "named_steps"):
        from src.explicabilidad import importancia_shap
        shap = importancia_shap(base, X, cm["muestra_importancia"], cm["semilla"])
        if shap is not None:
            total = sum(shap.values()) or 1
            return {c: v / total for c, v in shap.items()}, "shap"
    return mt.importancia(lambda d: io.predecir(modelo, nombre, d), X, cm["semilla"]), "permutacion"


def construir_referencia(cfg, modelos):
    """Referencia de entrenamiento (p1-p6): perfiles, importancias, cortes y relación variable-target."""
    cm = cfg["cartera_monitoreo"]
    partes = []
    for i, mes in enumerate(cm["referencia_meses"]):
        d = datos.cargar_particion(cfg["input_dir"], mes)
        partes.append(d.sample(min(len(d), cm["muestra_por_mes"]), random_state=cm["semilla"] + i))
    ref = pd.concat(partes, ignore_index=True)
    fija = ref[ref.partition.isin(cm["meses_referencia_score"])].reset_index(drop=True)
    score_ref = fija[fija.partition == cm["meses_referencia_score"][-1]].reset_index(drop=True)
    fuera = set(cfg["cartera"]["no_features"])
    out = {"formato": 4, "modelos": {}, "meses_score": cm["meses_referencia_score"], "versiones": {n: i["version"] for n, (_, i) in modelos.items()}}
    scores, scores_fijos = {}, {}
    for nombre, (modelo, _) in modelos.items():
        cols = [c for c in modelo.feature_names_in_ if c not in fuera]
        muestra = score_ref.sample(min(len(score_ref), cm["muestra_importancia"]), random_state=cm["semilla"])
        imp, metodo = importancia_variables(cfg, modelo, nombre, muestra)
        scores[nombre] = np.asarray(io.predecir(modelo, nombre, score_ref), float)
        score_fijo = np.asarray(io.predecir(modelo, nombre, fija), float)
        perfil_score = mt.perfil(score_fijo)
        scores_fijos[nombre] = score_fijo
        filas, y = _objetivo(ref, cfg, nombre)
        relacion = {}
        for v in sorted(cols, key=lambda c: -imp.get(c, 0))[:cm["top_variables"]]:
            p = mt.perfil(filas[v], bins=5)
            idx, n = mt.tramos(filas[v], p)
            g = pd.Series(y.to_numpy()).groupby(idx)
            relacion[v] = {"perfil": p, "media": g.mean().reindex(range(n)).tolist(),
                           "peso": (g.size().reindex(range(n), fill_value=0) / len(idx)).tolist()}
        out["modelos"][nombre] = {
            "metodo_importancia": metodo,
            "perfiles": {c: mt.perfil(ref[c]) for c in cols},
            "importancia": {c: imp.get(c, 0) for c in cols},
            "perfil_score": perfil_score,
            "cortes_decil": np.unique(np.quantile(score_fijo, np.linspace(0.1, 0.9, 9))).tolist(),
            "relacion": relacion}
    # Referencia de negocio: real / esperado del 20 % superior de cada mes de la referencia fija (optimista:
    # son meses de entrenamiento)
    esperada = pd.Series(contratos.ganancia(scores_fijos["propension"], np.clip(scores_fijos["monto"], 0, None),
                                            scores_fijos["fuga"]))
    top = esperada.groupby(fija.partition).rank(method="first", ascending=False, pct=True) <= 0.2
    real = _real(fija)[top]
    out["ratio_negocio"] = float(real.sum() / esperada[top].sum()) if real.notna().all() else None
    return out


def obtener_referencia(cfg, modelos):
    ruta = io.dir_salida(cfg) / "referencia.json"
    versiones = {n: i["version"] for n, (_, i) in modelos.items()}
    if ruta.is_file():
        ref = json.loads(ruta.read_text(encoding="utf-8"))
        if ref["versiones"] == versiones and ref.get("meses_score") == cfg["cartera_monitoreo"]["meses_referencia_score"] and ref.get("formato") == 4:
            return ref
    io.guardar_json(ruta, construir_referencia(cfg, modelos))
    return json.loads(ruta.read_text(encoding="utf-8"))


def backtest(cfg):
    """Métricas de backtesting del integrante 1: {propension:{auc}, monto:{mae}, fuga:{auc}}."""
    if io.es_simulado(cfg):
        return {"propension": {"auc": 0.5}, "monto": {"mae": 15000.0}, "fuga": {"auc": 0.5}}
    ruta = io.ROOT / cfg["cartera_monitoreo"]["metricas_backtest"]
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}: lo entrega el integrante 1 con las métricas de backtesting")
    return json.loads(ruta.read_text(encoding="utf-8"))


def _scores(cfg, mes, modelos):
    ruta = io.dir_salida(cfg) / mes / "scores_cartera.csv"
    ctx = ruta.parent / "contexto.json"
    versiones = {n: i["version"] for n, (_, i) in modelos.items()}
    previo = json.loads(ctx.read_text(encoding="utf-8")) if ruta.is_file() and ctx.is_file() else None
    vigente = previo is not None and {n: i["version"] for n, i in previo["modelos"].items()} == versiones \
        and previo.get("correccion") == inferencia.correcciones(modelos)
    if not vigente:
        inferencia.puntuar_mes(cfg, mes, modelos)
    return pd.read_csv(ruta)


def historial(cfg, mes):
    """Reportes de meses anteriores, en orden."""
    out = []
    for f in io.dir_monitoreo(cfg).glob("monitoreo_p*.json"):
        n = int(f.stem.split("_p")[1])
        if n < int(mes[1:]):
            out.append((n, json.loads(f.read_text(encoding="utf-8"))))
    return [r for _, r in sorted(out, key=lambda x: x[0])]


def _clave(i):
    return i["modelo"], i["indicador"], i["segmento"]


def alertas_preventivas(reportes, meses=3, horizonte=2):
    """Extra: empeora `meses` seguidos, aún no está en rojo y al mismo ritmo lo cruzaría pronto."""
    if len(reportes) < meses:
        return []
    ultimos = [{_clave(i): i for i in r["indicadores"] if i["tipo"] != "preventiva"} for r in reportes[-meses:]]
    out = []
    for clave, actual in ultimos[-1].items():
        serie = [u.get(clave, {}).get("gravedad") for u in ultimos]
        limite = actual.get("limite_rojo")
        if limite is None or any(v is None for v in serie) or actual["estado"] == "rojo":
            continue
        pasos = np.diff(serie)
        if (pasos > 0).all() and serie[-1] + horizonte * pasos.mean() >= limite:
            # en negocio el límite proyectado es el de ámbar: el rojo exige dos meses por encima
            meta = f"superaría el límite de caída ({limite:.0%})" if clave[1] == "ganancia_top20" else "llegaría a rojo"
            out.append({**actual, "tipo": "preventiva", "estado": "ambar",
                        "accion": f"Empeora {meses} meses seguidos y {meta} en hasta {horizonte} meses. "
                                  + accion(actual["indicador"], "ambar"),
                        "serie": serie})
    return out


def _drift(cfg, ref, df, scores, previo, anterior, modelos):
    """Data drift, score drift y migración de los tres modelos."""
    cm = cfg["cartera_monitoreo"]
    col = {"propension": "p_toma", "monto": "monto_estimado", "fuga": "p_cancela"}
    indicadores, migraciones, psi_vars, distribucion, diagonales = [], [], [], [], {}
    act, ant = scores.set_index("key_value"), previo.set_index("key_value")
    for nombre in modelos:
        r = ref["modelos"][nombre]
        valores = {c: mt.psi(p["prop"], mt.proporciones(df[c], p)) for c, p in r["perfiles"].items()}
        total = sum(r["importancia"].values()) or 1
        ponderado = sum(valores[c] * r["importancia"][c] for c in valores) / total
        indicadores.append(por_umbral(nombre, "data_drift", "psi_ponderado", ponderado, 0.0, ponderado, cm["psi"]))
        orden = sorted(valores, key=lambda c: -valores[c] * r["importancia"][c])
        for c in orden[:10]:
            indicadores.append(por_umbral(nombre, "data_drift", "psi_variable", valores[c], 0.0, valores[c],
                                          cm["psi"], segmento=c))
        psi_vars += [{"modelo": nombre, "variable": c, "psi": valores[c], "importancia": r["importancia"][c]}
                     for c in orden]
        s = mt.psi(r["perfil_score"]["prop"], mt.proporciones(scores[col[nombre]], r["perfil_score"]))
        indicadores.append(por_umbral(nombre, "score_drift", "psi_score", s, 0.0, s, cm["psi"]))
        cortes = r["cortes_decil"]
        pct = np.bincount(np.searchsorted(cortes, act[col[nombre]]), minlength=len(cortes) + 1) / len(act) * 100
        pct_ant = np.bincount(np.searchsorted(cortes, ant[col[nombre]]), minlength=len(cortes) + 1) / len(ant) * 100
        distribucion += [{"modelo": nombre, "bucket": i + 1, "pct": v} for i, v in enumerate(pct)]
        m = mt.migracion(ant[col[nombre]], act[col[nombre]], cortes)
        migraciones += [{"modelo": nombre, "de": int(i), "a": int(j), "pct": m.loc[i, j]}
                        for i in m.index for j in m.columns]
        diag = float(np.diag(m.to_numpy()).mean())
        diagonales[nombre] = diag
        previa = (anterior or {}).get("diagonales", {}).get(nombre)
        cambio = max(float(np.max(np.abs(pct - pct_ant))), abs(diag - previa) if previa is not None else 0.0)
        indicadores.append(por_umbral(nombre, "score_drift", "migracion", diag, previa, cambio,
                                      cm["migracion_puntos"]))
    return indicadores, migraciones, psi_vars, distribucion, diagonales


def _desempeno(cfg, ref, base, df, scores):
    """Indicadores directos: solo con el target maduro."""
    cm = cfg["cartera_monitoreo"]
    col = {"propension": "p_toma", "monto": "monto_estimado", "fuga": "p_cancela"}
    out, calibracion = [], []
    pred_por_llave = scores.set_index("key_value")
    for nombre in col:
        filas, y = _objetivo(df, cfg, nombre)
        principales = ("error_mae", "sesgo_monto") if nombre == "monto" else ("caida_auc", "calibracion")
        if len(filas) < cm["min_filas_desempeno"]:
            out += [ind(nombre, "performance", i, None, None, "sin_dato") for i in principales + ("relacion_target",)]
            continue
        pred = pred_por_llave.loc[filas.key_value, col[nombre]].to_numpy()
        yv = y.to_numpy()
        if nombre == "monto":
            mae, sesgo = float(np.mean(np.abs(pred - yv))), float(np.mean(pred - yv))
            mae_ref = base["monto"]["mae"]
            aumento = (mae / mae_ref - 1) * 100
            out.append(por_umbral(nombre, "performance", "error_mae", mae, mae_ref, aumento, cm["mae_aumento_pct"]))
            rel = abs(sesgo) / max(yv.mean(), 1)
            out.append(por_umbral(nombre, "performance", "sesgo_monto", sesgo, 0.0, rel,
                                  {"ambar": cm["sesgo_relativo"] / 2, "rojo": cm["sesgo_relativo"]}))
        else:
            a = mt.auc(yv, pred)
            caida = (base[nombre]["auc"] - a) * 100
            i = por_umbral(nombre, "performance", "caida_auc", a, base[nombre]["auc"], caida, cm["caida_auc_puntos"])
            gini = 2 * a - 1
            i["gini"] = gini
            i["nivel_gini"] = "satisfactorio" if gini >= .5 else "aceptable" if gini >= .4 else "bajo"
            out.append(i)
            oe = float(yv.mean() / max(pred.mean(), 1e-9))
            out.append(por_umbral(nombre, "performance", "calibracion", oe, 1.0, abs(oe - 1), cm["ratio_oe"]))
            decil = pd.qcut(pd.Series(pred).rank(method="first"), 10, labels=False)
            for d, g in pd.DataFrame({"y": yv, "p": pred}).groupby(decil.to_numpy()):
                calibracion.append({"modelo": nombre, "decil": int(d) + 1, "observado": g.y.mean(),
                                    "esperado": g.p.mean()})
        for v, r in ref["modelos"][nombre]["relacion"].items():
            idx, n = mt.tramos(filas[v], r["perfil"])
            g = pd.Series(yv).groupby(idx)
            media = g.mean().reindex(range(n))
            peso = g.size().reindex(range(n), fill_value=0) / len(yv)
            ref_media = np.array(r["media"], float)
            ok = (peso.to_numpy() >= cm["tramo_relevante_pct"]) & np.isfinite(ref_media) \
                & (np.array(r["peso"]) >= cm["tramo_relevante_pct"])
            if not ok.any():
                continue
            a_, b_ = media.to_numpy()[ok], ref_media[ok]
            dif = float(np.max(np.abs(a_ - b_) / np.maximum(np.abs(b_), 1e-9)))
            cambia_orden = bool((np.argsort(a_) != np.argsort(b_)).any())
            rojo = cambia_orden or dif > cm["relacion_dif_relativa"]
            i = ind(nombre, "performance", "relacion_target", dif, 0.0, "rojo" if rojo else "verde", dif,
                    cm["relacion_dif_relativa"], segmento=v)
            i["cambia_orden"] = cambia_orden
            out.append(i)
    return out, calibracion


def _negocio(cfg, ref, df, scores, anterior):
    """Ganancia esperada vs real, orden de grupos y valor incremental."""
    cm, col = cfg["cartera_monitoreo"], cfg["cartera"]["col_ganancia"]
    t = df[["key_value"]].assign(venta=df["target"] if "target" in df else np.nan, real=_real(df).to_numpy())
    t = scores.merge(t, on="key_value", how="left", validate="one_to_one")
    grupos = []
    for g, x in t.groupby("grupo_ejec"):
        grupos.append({"grupo": int(g), "clientes": len(x), "ganancia_esperada": x[col].sum(),
                       "ganancia_real": x.real.sum() if x.real.notna().all() else None,
                       "tasa_venta": x.venta.mean()})
    out = []
    tasas = [g["tasa_venta"] for g in grupos]
    if np.isfinite(tasas).all():
        pct = mt.orden_grupos(tasas)
        u = cm["orden_grupos_pct"]
        out.append(por_umbral("cartera", "negocio", "orden_grupos", pct, 100.0, 100 - pct,
                              {"ambar": 100 - u["ambar"] + 1e-9, "rojo": 100 - u["rojo"] + 1e-9}))
    else:
        out.append(ind("cartera", "negocio", "orden_grupos", None, 100.0, "sin_dato"))
    resumen = {"esperada_total": t[col].sum(), "real_total": None, "real_top20": None, "incremental_vs_azar": None}
    ratio_ref = ref.get("ratio_negocio")
    if t.real.notna().all() and ratio_ref:
        top = t.nlargest(int(0.2 * len(t)), col)
        resumen.update(real_total=t.real.sum(), real_top20=top.real.sum(),
                       esperada_top20=top[col].sum(), incremental_vs_azar=top.real.sum() - 0.2 * t.real.sum())
        ratio = top.real.sum() / top[col].sum()
        caida = 1 - ratio / ratio_ref
        bajo = caida > cm["negocio_caida_relativa"]
        previo = [i for i in (anterior or {}).get("indicadores", [])
                  if i["indicador"] == "ganancia_top20" and i["tipo"] != "preventiva"]
        seguido = bajo and bool(previo) and previo[0]["estado"] in ("ambar", "rojo")
        out.append(ind("cartera", "negocio", "ganancia_top20", ratio, ratio_ref,
                       "rojo" if seguido else "ambar" if bajo else "verde", caida, cm["negocio_caida_relativa"]))
    else:
        out.append(ind("cartera", "negocio", "ganancia_top20", None, ratio_ref, "sin_dato"))
    return out, grupos, resumen


def aviso_relacion_target(reportes, modelo, variables=3, meses=2):
    """Aviso temprano de concept drift: la relación variable-target está en rojo en `variables` o más
    variables durante `meses` meses seguidos. Solo avisa: no dispara el gatillo del challenger."""
    if len(reportes) < meses:
        return None
    ultimos = reportes[-meses:]
    numeros = [int(str(r["mes"]).lstrip("pP")) for r in ultimos]
    if numeros != list(range(numeros[0], numeros[0] + meses)):
        return None  # meses no consecutivos: no hay evidencia sostenida
    rojas = [{i["segmento"] for i in r["indicadores"]
              if i["modelo"] == modelo and i["indicador"] == "relacion_target"
              and i["estado"] == "rojo" and i["tipo"] != "preventiva"} for r in ultimos]
    if all(len(v) >= variables for v in rojas):
        return {"meses": meses, "variables": sorted(rojas[-1])}
    return None


def diagnostico(indicadores):
    """Cruce drift x desempeño y gatillo del challenger, por modelo."""
    out = {}
    for m in ("propension", "monto", "fuga"):
        mios = [i for i in indicadores if i["modelo"] == m and i["tipo"] != "preventiva"]
        drift = any(i["estado"] in ("ambar", "rojo") for i in mios
                    if i["indicador"] in ("psi_ponderado", "psi_score"))
        directos = [i for i in mios if i["nivel"] == "performance"]
        if all(i["estado"] == "sin_dato" for i in directos):
            out[m] = {"drift": drift, "caso": "sin_target", "gatillo_challenger": False,
                      "accion": "Target aún no madura: decidir solo con alertas tempranas, sin reentrenar."}
            continue
        # Confirma concept drift: el indicador principal en rojo, o dos directos distintos en rojo
        rojos = {i["indicador"] for i in directos if i["estado"] == "rojo"}
        principal = "error_mae" if m == "monto" else "caida_auc"
        cae = principal in rojos or len(rojos) >= 2
        caso, accion = {
            (False, False): ("todo_en_orden", "Mantener el champion."),
            (True, False): ("data_drift_benigno", "Vigilar; no reentrenar solo por esto."),
            (False, True): ("concept_drift", "Gatillo de challenger."),
            (True, True): ("data_y_concept_drift", "Gatillo de challenger y revisión de variables."),
        }[(drift, cae)]
        out[m] = {"drift": drift, "caso": caso, "gatillo_challenger": cae, "accion": accion}
    return out


def psi_movil(cfg, mes, scores, modelos):
    """Informativo: PSI del score frente a los meses anteriores. No genera semáforo ni alerta."""
    n = int(mes[1:])
    previos = [f"p{i}" for i in range(max(1, n - cfg["cartera_monitoreo"]["ventana_movil_meses"]), n)]
    previos = [p for p in previos if (Path(cfg["input_dir"]) / f"{p}_extrac.csv").is_file()]
    if not previos:
        return []
    ventana = pd.concat([_scores(cfg, p, modelos) for p in previos], ignore_index=True)
    col = {"propension": "p_toma", "monto": "monto_estimado", "fuga": "p_cancela"}
    out = []
    for nombre in modelos:
        p = mt.perfil(ventana[col[nombre]])
        out.append({"modelo": nombre, "meses": previos,
                    "psi": mt.psi(p["prop"], mt.proporciones(scores[col[nombre]], p))})
    return out


def duracion(cm, operativo, anteriores):
    """Inferencia + monitoreo frente al primer mes comparable (sin construir la referencia)."""
    total = operativo["segundos_total"]
    base = next((r["operativo"]["segundos_total"] for r in anteriores
                 if r["operativo"].get("construyo_referencia") is False), None)
    if base is None and not operativo["construyo_referencia"]:
        base = total
    if operativo["construyo_referencia"]:
        return ind("cartera", "operativo", "duracion", total, base, "sin_dato")
    ratio = total / max(base, 1e-9)
    return por_umbral("cartera", "operativo", "duracion", total, base, ratio, cm["tiempo_ratio"])


def volumen(cm, filas, anteriores):
    """Caída del número de clientes frente a una referencia fija (solo caídas; las subidas no alertan).
    La referencia móvil (promedio de hasta 3 meses previos) se devuelve solo como contexto, sin semáforo."""
    cfg = cm["volumen"]
    ratio = filas / cfg["referencia_filas"]
    estado = "rojo" if ratio < cfg["rojo"] else "ambar" if ratio < cfg["ambar"] else "verde"
    previas = [r["operativo"]["filas"] for r in anteriores[-3:] if r["operativo"].get("filas")]
    movil = sum(previas) / len(previas) if previas else None
    return ind("cartera", "operativo", "volumen", ratio, cfg["referencia_filas"], estado,
               gravedad=1 - ratio, limite=1 - cfg["rojo"]), movil


def anotar_tablero(cfg, mes, segundos, reintentos):
    """El tablero corre después del reporte: su duración y reintentos se añaden al JSON del mes."""
    ruta = io.dir_monitoreo(cfg) / f"monitoreo_{mes}.json"
    rep = json.loads(ruta.read_text(encoding="utf-8"))
    rep["operativo"]["tablero"] = {"segundos": round(segundos, 2), "reintentos": reintentos}
    io.guardar_json(ruta, rep)


def monitorear_mes(cfg, mes, modelos=None, reintentos=0):
    """Genera monitoreo_<mes>.json (solo agregados, nunca datos por cliente)."""
    inicio, cpu = time.time(), time.process_time()
    cm = cfg["cartera_monitoreo"]
    modelos = modelos or io.cargar_modelos(cfg)
    ruta_ref = io.dir_salida(cfg) / "referencia.json"
    antes = ruta_ref.stat().st_mtime_ns if ruta_ref.is_file() else None
    ref = obtener_referencia(cfg, modelos)
    construyo_ref = ruta_ref.stat().st_mtime_ns != antes
    scores = _scores(cfg, mes, modelos)
    mes_prev = f"p{int(mes[1:]) - 1}"
    previo = _scores(cfg, mes_prev, modelos)
    anteriores = historial(cfg, mes)
    anterior = anteriores[-1] if anteriores and anteriores[-1]["mes"] == mes_prev else None
    df = datos.cargar_particion(cfg["input_dir"], mes)

    indicadores, migraciones, psi_vars, distribucion, diagonales = _drift(
        cfg, ref, df, scores, previo, anterior, modelos)
    directos, calibracion = _desempeno(cfg, ref, backtest(cfg), df, scores)
    negocio, grupos, resumen = _negocio(cfg, ref, df, scores, anterior)
    indicadores += directos + negocio

    archivos = [f"{mes}_{s}.csv" for s in ("extrac", "data_extra", "targets_extra")]
    faltan = [a for a in archivos if not (Path(cfg["input_dir"]) / a).is_file()]
    indicadores.append(ind("cartera", "operativo", "llegada_datos", 3 - len(faltan), 3,
                           "rojo" if faltan else "verde"))
    movil = psi_movil(cfg, mes, scores, modelos)
    segundos, cpu_segundos = time.time() - inicio, time.process_time() - cpu
    ctx = io.dir_salida(cfg) / mes / "contexto.json"
    inferencia_op = json.loads(ctx.read_text(encoding="utf-8"))
    inferencia_op = {k: inferencia_op.get(k) for k in ("segundos", "cpu_segundos", "ram_max_mb", "reintentos")}
    operativo = {"segundos": segundos, "cpu_segundos": cpu_segundos, "ram_max_mb": io.ram_max_mb(),
                 "reintentos": reintentos, "inferencia": inferencia_op,
                 "segundos_total": (inferencia_op["segundos"] or 0) + segundos,
                 "construyo_referencia": construyo_ref, "filas": len(df), "archivos_faltantes": faltan}
    indicadores.append(duracion(cm, operativo, anteriores))
    ind_vol, operativo["filas_ref_movil"] = volumen(cm, len(df), anteriores)
    indicadores.append(ind_vol)

    rep = {"mes": mes, "simulado": io.es_simulado(cfg), "indicadores": indicadores, "migracion": migraciones,
           "grupos": grupos, "negocio": resumen, "psi_score_movil": movil, "psi_variables": psi_vars, "distribucion_score": distribucion,
           "calibracion": calibracion, "diagonales": diagonales,
           "operativo": operativo,
           "modelos": {n: {**i, "metodo_importancia": ref["modelos"][n]["metodo_importancia"]}
                       for n, (_, i) in modelos.items()}}
    rep["indicadores"] += alertas_preventivas(anteriores + [rep], cm["tendencia_meses"], cm["tendencia_horizonte"])
    rep["diagnostico"] = diagnostico(rep["indicadores"])
    for m, d in rep["diagnostico"].items():
        aviso = aviso_relacion_target(anteriores + [rep], m, **cm["aviso_relacion_target"])
        d["aviso_temprano"] = bool(aviso)
        if aviso and d["caso"] in ("todo_en_orden", "data_drift_benigno"):
            d["caso"] = "concept_drift_temprano"
            d["accion"] = (f"Vigilar: la relación variable-target está en rojo en {len(aviso['variables'])} variables "
                           f"durante {aviso['meses']} meses seguidos, sin caída del indicador principal. "
                           "Revisar esos tramos y preparar un challenger sin activarlo.")
    rep = io.limpio(rep)
    contratos.validar_monitoreo(rep)
    ruta = io.dir_monitoreo(cfg) / f"monitoreo_{mes}.json"
    io.guardar_json(ruta, rep)
    tags = {"mes": mes, **{f"{n}_train_run_id": i["run_id"] for n, (_, i) in modelos.items()},
            **{f"{n}_diagnostico": d["caso"] for n, d in rep["diagnostico"].items()}}
    met = {f"{i['modelo']}_{i['indicador']}": i["valor"] for i in rep["indicadores"]
           if i["segmento"] == "total" and i["tipo"] != "preventiva"}
    met.update(inferencia_segundos=inferencia_op["segundos"], monitoreo_segundos=segundos,
               monitoreo_cpu_segundos=cpu_segundos, monitoreo_ram_max_mb=operativo["ram_max_mb"],
               reintentos=reintentos + (inferencia_op["reintentos"] or 0))
    io.registrar(cfg, "monitoreo", f"monitoreo_{mes}", tags, met, [ruta])
    return ruta


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--mes", default="todos")
    args = a.parse_args()
    cfg = io.cargar_config()
    modelos = io.cargar_modelos(cfg)
    for m in inferencia.meses_a_procesar(cfg, args.mes):
        print(monitorear_mes(cfg, m, modelos), flush=True)

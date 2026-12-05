"""Secciones del tablero por nivel de monitoreo. Solo leen los reportes: no recalculan umbrales."""
from __future__ import annotations

from html import escape

MODELOS = ("propension", "monto", "fuga", "cartera")
NIVELES = (("data_drift", "Datos"), ("score_drift", "Scores"), ("performance", "Desempeño"),
           ("negocio", "Negocio"), ("operativo", "Operación"))
ORDEN = {"rojo": 3, "ambar": 2, "verde": 1, "sin_dato": 0}
COLOR = {"rojo": "#fbe3e5", "ambar": "#fff0c2", "verde": "#e2f4e8", "sin_dato": "#f0f0f0"}


def _t(v):
    return escape("—" if v is None else str(v), quote=True)


def _n(v, dec=3):
    return f"{v:,.{dec}f}" if isinstance(v, (int, float)) else "—"


def _celda(texto, estado=None):
    estilo = f" style='background:{COLOR.get(estado, 'transparent')}'" if estado else ""
    return f"<td{estilo}>{_t(texto)}</td>"


def _tabla(cabeza, filas):
    h = "".join(f"<th>{_t(c)}</th>" for c in cabeza)
    b = "".join(f"<tr>{f}</tr>" for f in filas) or f"<tr><td colspan='{len(cabeza)}'>Sin datos</td></tr>"
    return f"<div style='overflow-x:auto'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def _peor(inds):
    return max((i["estado"] for i in inds), key=lambda e: ORDEN.get(e, 0), default="sin_dato")


def _buscar(rep, modelo, indicador):
    return next((i for i in rep["indicadores"] if i["modelo"] == modelo and i["indicador"] == indicador
                 and i.get("tipo") != "preventiva"), None)


def _analisis(objetivo, pregunta, accion):
    return (f"<p><strong>Objetivo:</strong> {_t(objetivo)}<br><strong>Pregunta:</strong> {_t(pregunta)}<br>"
            f"<strong>Acción:</strong> {_t(accion)}</p>")


def _acciones(inds):
    """Cada alerta de la sección con su acción publicada por el monitoreo."""
    alertas = sorted((i for i in inds if i["estado"] in ("rojo", "ambar")), key=lambda i: -ORDEN[i["estado"]])
    if not alertas:
        return "<p>Sin alertas en este nivel.</p>"
    return "<h3>Alertas y acción recomendada</h3>" + _tabla(
        ("Modelo", "Indicador", "Segmento", "Valor", "Estado", "Acción"),
        ["".join((_celda(i["modelo"]), _celda(i["indicador"]), _celda(i.get("segmento")), _celda(_n(i.get("valor"))),
                  _celda(i["estado"], i["estado"]), _celda(i.get("accion")))) for i in alertas])


def _tendencia(reportes, pares):
    filas = []
    for modelo, indicador, nombre in pares:
        celdas = [_celda(modelo), _celda(nombre)]
        for r in reportes:
            i = _buscar(r, modelo, indicador)
            celdas.append(_celda(_n(i.get("valor")), i["estado"]) if i else _celda("—"))
        filas.append("".join(celdas))
    return _tabla(["Modelo", "Indicador"] + [str(r["mes"]).upper() for r in reportes], filas)


def _resumen(actual):
    filas = []
    for m in MODELOS:
        inds = [i for i in actual["indicadores"] if i["modelo"] == m]
        if not inds:
            continue
        peso = (ORDEN[_peor(inds)], sum(i["estado"] == "rojo" for i in inds), sum(i["estado"] == "ambar" for i in inds))
        celdas = [_celda(m)]
        for nivel, _ in NIVELES:
            sub = [i for i in inds if i["nivel"] == nivel]
            celdas.append(_celda(_peor(sub), _peor(sub)) if sub else _celda("—"))
        filas.append((peso, "".join(celdas)))
    return _tabla(["Modelo"] + [n for _, n in NIVELES], [f for _, f in sorted(filas, reverse=True)])


def _migracion(actual):
    partes = []
    for m in ("propension", "monto", "fuga"):
        datos = [x for x in actual.get("migracion", []) if x["modelo"] == m]
        if not datos:
            continue
        ids = sorted({x["de"] for x in datos} | {x["a"] for x in datos})
        val = {(x["de"], x["a"]): x["pct"] for x in datos}
        filas = []
        for de in ids:
            celdas = [f"<th>{de}</th>"]
            for a in ids:
                v = val.get((de, a), 0.0)
                celdas.append(f"<td style='background:rgba(35,110,70,{min(v, 100) / 160:.2f})'>{v:.0f}</td>")
            filas.append("".join(celdas))
        diag = actual.get("diagonales", {}).get(m)
        partes.append(f"<h3>Migración de buckets · {_t(m)} (se mantiene: {_n(diag, 1)} %)</h3>"
                      + _tabla(["De \\ A"] + ids, filas))
    return "".join(partes) or "<p>Sin matriz de migración.</p>"


def construir_secciones(reportes):
    actual = reportes[-1]
    mes = str(actual["mes"]).upper()
    de = lambda *niveles: [i for i in actual["indicadores"] if i["nivel"] in niveles]
    modelos = ("propension", "monto", "fuga")
    out = [f"<section id='niveles'><h2>Resumen por modelo y nivel · {mes}</h2>"
           + _analisis("Ubicar rápido dónde está el problema.", "¿Qué modelo y nivel requieren atención primero?",
                       "Revisar de arriba hacia abajo: el orden es por severidad.") + _resumen(actual)]
    diag = actual.get("diagnostico") or {}
    if diag:
        out.append("<h3>Diagnóstico de concept drift</h3>" + _tabla(
            ("Modelo", "Diagnóstico", "Gatillo de challenger", "Acción"),
            ["".join((_celda(m), _celda(d.get("caso")), _celda("Sí" if d.get("gatillo_challenger") else "No"),
                      _celda(d.get("accion")))) for m, d in diag.items()]))
    out.append("</section>")

    out.append("<section id='control'><h2>Control de ejecución · data drift y score drift</h2>" + _analisis(
        "Alerta temprana sin esperar el target.", "¿Cambiaron los datos o los scores?",
        "Validar fuentes antes de la campaña; no reentrenar solo por drift."))
    out.append(_tendencia(reportes, [(m, i, n) for m in modelos for i, n in
                                     (("psi_ponderado", "PSI ponderado"), ("psi_score", "PSI del score"),
                                      ("migracion", "Se mantiene en su bucket (%)"))]))
    variables = sorted(actual.get("psi_variables", []), key=lambda v: -v["psi"])
    out.append(f"<h3>Variables con mayor PSI · {mes}</h3>" + _tabla(
        ("Modelo", "Variable", "PSI", "Importancia"),
        ["".join((_celda(v["modelo"]), _celda(v["variable"]), _celda(_n(v["psi"])), _celda(_n(v["importancia"]))))
         for m in modelos for v in [x for x in variables if x["modelo"] == m][:5]]))
    out.append(_migracion(actual) + _acciones(de("data_drift", "score_drift")) + "</section>")

    out.append("<section id='performance'><h2>Performance frente al backtest</h2>" + _analisis(
        "Confirmar si el modelo sigue entendiendo al cliente.", "¿Cayó el desempeño cuando llegó el target?",
        "Rojo en el indicador principal: preparar challenger y revisar variables."))
    filas = []
    for r in reportes:
        for i in r["indicadores"]:
            if i["nivel"] == "performance" and i["indicador"] in ("caida_auc", "calibracion", "error_mae", "sesgo_monto") \
                    and i.get("tipo") != "preventiva":
                filas.append("".join((_celda(str(r["mes"]).upper()), _celda(i["modelo"]), _celda(i["indicador"]),
                                      _celda(_n(i.get("valor"))), _celda(_n(i.get("referencia"))),
                                      _celda(_n(i.get("gini"))), _celda(i["estado"], i["estado"]))))
    out.append(_tabla(("Mes", "Modelo", "Indicador", "Valor", "Referencia (backtest)", "Gini", "Estado"), filas))
    out.append("<p>Umbrales: caída de AUC 2 / 5 puntos; |O/E − 1| 0.1 / 0.2; aumento de MAE 10 % / 25 % "
               "(ámbar / rojo). «sin_dato» significa target aún no disponible.</p>")
    out.append(_acciones(de("performance")) + "</section>")

    out.append("<section id='valor'><h2>Negocio · grupos y valor incremental</h2>" + _analisis(
        "Verificar que el orden de los grupos genere valor.", "¿El 20 % superior rinde más que contactar al azar?",
        "Si cae dos meses seguidos, revisar la selección antes de la campaña."))
    filas = []
    for r in reportes:
        n = r.get("negocio") or {}
        orden = _buscar(r, "cartera", "orden_grupos")
        filas.append("".join((_celda(str(r["mes"]).upper()), _celda(_n(n.get("esperada_total"), 0)),
                              _celda(_n(n.get("real_total"), 0)), _celda(_n(n.get("real_top20"), 0)),
                              _celda(_n(n.get("incremental_vs_azar"), 0)),
                              _celda(_n(orden.get("valor"), 1), orden["estado"]) if orden else _celda("—"))))
    out.append(_tabla(("Mes", "Esperada", "Real", "Real top 20 %", "Incremental vs. azar", "Orden de grupos (%)"), filas))
    out.append(f"<h3>Eficiencia por grupo de ejecución · {mes}</h3>" + _tabla(
        ("Grupo", "Clientes", "Ganancia esperada", "Ganancia real", "Tasa de venta"),
        ["".join((_celda(g["grupo"]), _celda(_n(g.get("clientes"), 0)), _celda(_n(g.get("ganancia_esperada"), 0)),
                  _celda(_n(g.get("ganancia_real"), 0)),
                  _celda(f"{g['tasa_venta']:.1%}" if g.get("tasa_venta") is not None else "—")))
         for g in actual.get("grupos", [])]))
    out.append(_acciones(de("negocio")) + "</section>")

    out.append("<section id='operativo'><h2>Operativo · ejecución y tendencia</h2>" + _analisis(
        "Confirmar que la corrida del mes es confiable.", "¿Llegaron los datos y el proceso corrió normal?",
        "Ante faltantes, reintentos o demoras: revisar logs y recursos antes de publicar."))
    filas = []
    for r in reportes:
        o = r.get("operativo") or {}
        inf = o.get("inferencia") or {}
        estado = _peor([i for i in r["indicadores"] if i["nivel"] == "operativo"])
        filas.append("".join((_celda(str(r["mes"]).upper()), _celda(_n(o.get("filas"), 0)),
                              _celda(len(o.get("archivos_faltantes") or [])), _celda(_n(o.get("segundos_total"), 1)),
                              _celda(_n(o.get("ram_max_mb"), 0)), _celda(_n(inf.get("reintentos"), 0)),
                              _celda(_n(o.get("reintentos"), 0)), _celda(estado, estado))))
    out.append(_tabla(("Mes", "Filas", "Archivos faltantes", "Segundos", "RAM máx. (MB)", "Reintentos inferencia",
                       "Reintentos monitoreo", "Estado"), filas))
    out.append(_acciones(de("operativo")) + "</section>")

    previas = [i for i in actual["indicadores"] if i.get("tipo") == "preventiva"]
    out.append("<section id='preventivas'><h2>Alertas preventivas por tendencia</h2>" + _analisis(
        "Avisar antes de llegar a rojo.", "¿Qué indicador empeora varios meses seguidos?",
        "Actuar antes de la siguiente corrida.") + _acciones(previas) + "</section>")
    return "".join(out)

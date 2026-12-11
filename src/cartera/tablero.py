"""Tablero ejecutivo de cartera (contrato C3).

Lee JSON mensuales, valida sin recalcular semáforos y genera HTML autocontenido.
Los reportes marcados como simulados solo se usan para desarrollo.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path

from .comun.contratos import validar_monitoreo
from .comun_io import ROOT, dir_reportes, es_simulado

NIVELES = {"data_drift": "Deriva de datos", "score_drift": "Deriva de scores",
           "performance": "Desempeño de modelos", "negocio": "Indicadores de negocio",
           "operativo": "Operación"}


def _txt(x):
    return escape("—" if x is None else str(x), quote=True)


def _num(x, dec=2):
    try:
        return f"{float(x):,.{dec}f}"
    except (TypeError, ValueError, OverflowError):
        return "—"


def _orden(mes):
    s = str(mes)
    m = re.fullmatch(r"[pP](\d+)", s)
    return (0, int(m.group(1))) if m else (1, s)


def _config(cfg):
    """Resuelve rutas conforme a comun_io cuando recibe config.yaml completo.

    `entrada` y `salida` opcionales siguen disponibles para pruebas aisladas.
    """
    if not isinstance(cfg, dict):
        raise TypeError("cfg debe ser un diccionario")
    sec = cfg.get("cartera_tablero", cfg)
    if not isinstance(sec, dict):
        raise TypeError("cartera_tablero debe ser un diccionario")

    config_completa = "cartera_inferencia" in cfg and "cartera" in cfg
    if config_completa:
        base_reportes = dir_reportes(cfg)
        entrada = Path(sec["entrada"]) if sec.get("entrada") else base_reportes / "data"
        # En simulación, evita escribir el tablero oficial con resultados ficticios.
        salida = Path(sec["salida"]) if sec.get("salida") else Path("reports/tablero_cartera.html")
        if not salida.is_absolute():
            if es_simulado(cfg):
                # Ruta relativa a reports, sin duplicar el componente 'reports'.
                partes = salida.parts
                if partes and partes[0].lower() == "reports":
                    salida = Path(*partes[1:])
                salida = base_reportes / salida
            else:
                salida = ROOT / salida
    else:
        entrada = Path(sec.get("entrada", "reports/data"))
        salida = Path(sec.get("salida", "reports/tablero_cartera.html"))
    return entrada, salida


def _cargar(directorio):
    if not directorio.is_dir():
        raise FileNotFoundError(f"No existe la carpeta: {directorio}")
    archivos = sorted(directorio.glob("monitoreo_*.json"))
    if not archivos:
        raise FileNotFoundError(f"No hay JSON en: {directorio}")
    reportes, meses = [], set()
    for archivo in archivos:
        try:
            with archivo.open(encoding="utf-8-sig") as fh:
                rep = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Error leyendo {archivo}: {exc}") from exc
        if not isinstance(rep, dict):
            raise ValueError(f"{archivo}: se esperaba un objeto JSON")
        try:
            validar_monitoreo(rep)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{archivo}: C3 inválido: {exc}") from exc
        for campo in ("indicadores", "migracion", "grupos"):
            if not isinstance(rep[campo], list):
                raise ValueError(f"{archivo}: {campo} debe ser lista")
        mes = str(rep["mes"])
        if mes in meses:
            raise ValueError(f"Mes duplicado: {mes}")
        meses.add(mes)
        reportes.append(rep)
    return sorted(reportes, key=lambda r: _orden(r["mes"]))


def _tabla(filas, columnas):
    cab = "".join(f"<th>{_txt(t)}</th>" for _, t in columnas)
    cuerpo = "".join("<tr>" + "".join(f"<td>{_txt(f.get(k))}</td>" for k, _ in columnas) + "</tr>" for f in filas)
    if not cuerpo:
        cuerpo = f"<tr><td colspan='{len(columnas)}'>Sin datos disponibles</td></tr>"
    return f"<div class='tablewrap'><table><thead><tr>{cab}</tr></thead><tbody>{cuerpo}</tbody></table></div>"


def _indicadores(filas):
    filas = sorted(filas, key=lambda f: (0 if f["estado"] == "rojo" else 1 if f["estado"] == "ambar" else 2,
                                             f["modelo"], f["indicador"]))
    rows = []
    for f in filas:
        est = f["estado"]
        rows.append("<tr>" + f"<td>{_txt(f['modelo'])}</td><td>{_txt(NIVELES.get(f['nivel'], f['nivel']))}</td>"
                    + f"<td>{_txt(f['indicador'])}</td><td>{_txt(f.get('segmento'))}</td>"
                    + f"<td>{_txt(f.get('valor'))}</td><td><span class='pill {est}'>{_txt(est)}</span></td>"
                    + f"<td class='action'>{_txt(f.get('accion') or 'Sin acción requerida')}</td></tr>")
    return ("<div class='tablewrap'><table><thead><tr><th>Modelo</th><th>Nivel</th><th>Indicador</th>"
            "<th>Segmento</th><th>Valor</th><th>Estado</th><th>Acción</th></tr></thead><tbody>"
            + ("".join(rows) if rows else "<tr><td colspan='7'>Sin indicadores</td></tr>") + "</tbody></table></div>")


def _kpi(nombre, valor, nota="", alerta=False):
    return (f"<div class='kpi {'caution' if alerta else ''}'><span>{_txt(nombre)}</span>"
            f"<strong>{_txt(valor)}</strong><small>{_txt(nota)}</small></div>")


def _migracion(rep):
    """Matriz compacta para el último periodo; nunca recalcula porcentajes."""
    modelos = sorted({str(m["modelo"]) for m in rep["migracion"]})
    partes = []
    for modelo in modelos:
        datos = [m for m in rep["migracion"] if str(m["modelo"]) == modelo]
        ids = sorted({str(m["de"]) for m in datos} | {str(m["a"]) for m in datos},
                     key=lambda v: (0, int(v)) if v.isdigit() else (1, v))
        lookup = {(str(m["de"]), str(m["a"])): m["pct"] for m in datos}
        head = "".join(f"<th>{_txt(x)}</th>" for x in ids)
        rows = []
        for de in ids:
            celdas = []
            for a in ids:
                val = lookup.get((de, a))
                try:
                    peso = max(0.0, min(1.0, float(val) / 100)) if val is not None else 0
                except (TypeError, ValueError):
                    peso = 0
                bg = f"rgba(23,118,65,{0.08 + 0.78 * peso:.3f})" if val is not None else "#fafafa"
                celdas.append(f"<td class='heat' style='background:{bg}' title='Grupo { _txt(de) } a {_txt(a)}'>"
                              f"{_txt(_num(val, 1)) if val is not None else '—'}</td>")
            rows.append(f"<tr><th>{_txt(de)}</th>{''.join(celdas)}</tr>")
        partes.append(f"<h3>{_txt(modelo)}</h3><div class='tablewrap matrix'><table><thead><tr><th>De / A</th>{head}</tr>"
                      + "</thead><tbody>" + "".join(rows) + "</tbody></table></div>")
    return "".join(partes) if partes else "<p>No hay migraciones reportadas.</p>"


def generar(cfg):
    """Genera tablero ejecutivo; devuelve Path del archivo HTML."""
    entrada, salida = _config(cfg)
    reportes = _cargar(entrada)
    if "cartera_inferencia" in cfg and "cartera" in cfg and not es_simulado(cfg):
        if any(r.get("simulado") is True for r in reportes):
            raise ValueError("El tablero real no puede usar reportes simulados")
    actual = reportes[-1]
    mes = str(actual["mes"])
    todos = [i for r in reportes for i in r["indicadores"]]
    indicadores = actual["indicadores"]
    alertas = [i for i in indicadores if i["estado"] in ("rojo", "ambar")]
    alertas.sort(key=lambda i: (0 if i["estado"] == "rojo" else 1, i["modelo"], i["indicador"]))
    conteo = Counter(i["estado"] for i in indicadores)
    modelos = sorted({i["modelo"] for i in indicadores})
    grupos = actual["grupos"]
    # Calcular la ganancia esperada independientemente de la real.
    esperada = sum(float(g["ganancia_esperada"]) for g in grupos) if grupos else None
    clientes = sum(float(g["clientes"]) for g in grupos) if grupos else None

    # No interpretar los resultados no maduros como ganancia cero.
    hay_real = bool(grupos) and all(
        g.get("ganancia_real") is not None for g in grupos
    )
    real = sum(float(g["ganancia_real"]) for g in grupos) if hay_real else None

    cumplimiento = (
        100 * real / esperada
        if real is not None and esperada
        else None
    )
    brecha = (
        real - esperada
        if real is not None and esperada is not None
        else None
    )
    simulado = any(r.get("simulado") is True for r in reportes)
    mixto = simulado and not all(r.get("simulado") is True for r in reportes)
    kpis = (_kpi("Ganancia esperada", _num(esperada), "Último periodo")
            + _kpi("Ganancia real", _num(real), "Último periodo")
            + _kpi("Cumplimiento", f"{_num(cumplimiento, 1)}%" if cumplimiento is not None else "—",
                   "Real / esperada")
            + _kpi("Brecha de ganancia", _num(brecha), "Real menos esperada", brecha is not None and brecha < 0))
    if esperada and real is not None:
        pct = max(0, min(100, 100 * real / esperada))
        comparacion = (f"<div class='bars'><p>Esperada <strong>{_num(esperada)}</strong></p>"
                       f"<div class='track'><div class='fill' style='width:100%'></div></div>"
                       f"<p>Real <strong>{_num(real)}</strong></p>"
                       f"<div class='track'><div class='fill light' style='width:{pct:.2f}%'></div></div></div>")
    else:
        comparacion = "<p>Sin valores suficientes para comparar ganancias.</p>"
    if brecha is None:
        decision = "Validar la disponibilidad de resultados de negocio antes de decidir."
    elif brecha < 0:
        decision = "La ganancia real está por debajo de la esperada. Revisar los grupos con mayor brecha y sus tasas de venta antes de ajustar la estrategia."
    else:
        decision = "La ganancia real alcanza o supera la esperada. Verificar la sostenibilidad del resultado y continuar el seguimiento por grupo."
    if conteo["rojo"]:
        decision += " Además, priorizar la revisión de las alertas rojas emitidas por monitoreo."
    elif conteo["ambar"]:
        decision += " Dar seguimiento preventivo a las alertas ámbar."
    grupos_rows = []
    for g in sorted(grupos, key=lambda x: (0, int(str(x['grupo']))) if str(x['grupo']).isdigit() else (1, str(x['grupo']))):
        try:
            diferencia = float(g["ganancia_real"]) - float(g["ganancia_esperada"])
        except (TypeError, ValueError):
            diferencia = None
        try:
            tasa = 100 * float(g["tasa_venta"])
        except (TypeError, ValueError):
            tasa = None
        grupos_rows.append({"grupo": g["grupo"], "clientes": g["clientes"],
                            "esperada": _num(g["ganancia_esperada"]), "real": _num(g["ganancia_real"]),
                            "brecha": _num(diferencia), "tasa": f"{_num(tasa,1)}%" if tasa is not None else "—"})
    conteos_modelo = []
    for modelo in modelos:
        datos = [i for i in indicadores if i["modelo"] == modelo]
        c = Counter(i["estado"] for i in datos)
        conteos_modelo.append({"modelo": modelo, "rojo": c["rojo"], "ambar": c["ambar"],
                               "verde": c["verde"], "sin_dato": c["sin_dato"]})
    historial_rows = []
    serie_negocio = []

    for rep in reportes:
        c = Counter(i["estado"] for i in rep["indicadores"])
        gs = rep["grupos"]

        try:
            exp = sum(float(g["ganancia_esperada"]) for g in gs) if gs else None
        except (TypeError, ValueError, OverflowError):
            exp = None

        try:
            if gs and all(g.get("ganancia_real") is not None for g in gs):
                rea = sum(float(g["ganancia_real"]) for g in gs)
            else:
                rea = None
        except (TypeError, ValueError, OverflowError):
            rea = None

        cumpl = (
            f"{_num(100 * rea / exp, 1)}%"
            if rea is not None and exp
            else _num(None)
        )

        historial_rows.append({
            "mes": rep["mes"],
            "cumplimiento": cumpl,
            "rojo": c["rojo"],
            "ambar": c["ambar"]
        })

        if exp is not None:
            serie_negocio.append((str(rep["mes"]), exp, rea))
    # El resumen ejecutivo muestra tres grupos prioritarios; el detalle queda plegado.
    grupos_prioridad = []

    for g in grupos:
        try:
            esperada_g = float(g["ganancia_esperada"])
            real_g = (
                float(g["ganancia_real"])
                if g.get("ganancia_real") is not None
                else None
            )
            tasa = float(g["tasa_venta"]) * 100

            grupos_prioridad.append({
                "grupo": g["grupo"],
                "clientes": g["clientes"],
                "esperada_val": esperada_g,
                "esperada": _num(esperada_g),
                "brecha_val": (
                    real_g - esperada_g
                    if real_g is not None else None
                ),
                "brecha": (
                    _num(real_g - esperada_g)
                    if real_g is not None else "?"
                ),
                "tasa": f"{_num(tasa, 1)}%"
            })
        except (ValueError, TypeError, OverflowError):
            continue

    hay_brechas = bool(grupos_prioridad) and all(
        g["brecha_val"] is not None for g in grupos_prioridad
    )

    if hay_brechas:
        grupos_prioridad.sort(key=lambda g: g["brecha_val"])
        prioritarios = _tabla(
            grupos_prioridad[:3],
            [("grupo", "Grupo"), ("clientes", "Clientes"),
             ("brecha", "Brecha"), ("tasa", "Tasa de venta")]
        )
        prioridad_descripcion = (
            "Tres grupos con mayor brecha negativa de ganancia real "
            "respecto de la esperada."
        )
    else:
        grupos_prioridad.sort(
            key=lambda g: g["esperada_val"], reverse=True
        )
        prioritarios = (
            "<p><strong>Priorización provisional:</strong> "
            "ganancia real aún no disponible.</p>"
            + _tabla(
                grupos_prioridad[:3],
                [("grupo", "Grupo"), ("clientes", "Clientes"),
                 ("esperada", "Ganancia esperada"),
                 ("tasa", "Tasa de venta")]
            )
        )
        prioridad_descripcion = (
            "Tres grupos con mayor ganancia esperada. "
            "La brecha real todavía no está disponible."
        )

    # Barras CSS autonomas para el grafico.
    grafico = []
    maximo = max((max(e, r if r is not None else 0, 0) for _, e, r in serie_negocio), default=0) or 1
    for periodo, e, r in serie_negocio:
        largo_e = max(0, min(100, e / maximo * 100))
        largo_r = max(0, min(100, r / maximo * 100)) if r is not None else 0
        grafico.append(
            f"<div class='trendrow'><strong>{_txt(periodo)}</strong><div class='trendbars'>"
            f"<div class='trendline'><span class='trendlabel'>Esperada</span><div class='track'><div class='fill' style='width:{largo_e:.2f}%'></div></div><span>{_txt(_num(e))}</span></div>"
            f"<div class='trendline'><span class='trendlabel'>Real</span><div class='track'><div class='fill light' style='width:{largo_r:.2f}%'></div></div><span>{_txt(_num(r))}</span></div>"
            "</div></div>")
    grafico_html = "".join(grafico) or "<p>Sin datos históricos comparables.</p>"
    advertencia = ("<div class='notice'>⚠ DATOS SIMULADOS / DEMOSTRACIÓN. No utilizar estas cifras para decisiones reales ni como resultados oficiales.</div>" if simulado else "")
    if mixto:
        advertencia += "<div class='notice'>⚠ Se mezclaron periodos de prueba y no simulados; revisar la fuente antes de utilizar el tablero.</div>"
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!doctype html><html lang='es'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Tablero ejecutivo de cartera</title><style>
:root{{--green:#126b3a;--green2:#238451;--mint:#edf7f0;--line:#dce9df;--text:#183c28;--muted:#536c5a}}
*{{box-sizing:border-box}} body{{margin:0;background:#f5faf6;color:var(--text);font:15px/1.5 system-ui,Segoe UI,sans-serif}}
header{{background:var(--green);color:white;padding:26px max(20px,calc((100% - 1120px)/2))}}
header h1{{margin:.15rem 0;font-size:clamp(1.35rem,3vw,2rem)}} header p{{margin:.3rem 0;color:#e4f2e8}}
main{{max-width:1120px;margin:auto;padding:22px 16px 55px}} section{{background:white;border:1px solid var(--line);border-radius:14px;padding:22px;margin:16px 0;box-shadow:0 3px 12px #163b2310}}
h2{{font-size:1.2rem;margin:0 0 12px}} h3{{font-size:1rem}} .muted{{color:var(--muted)}} .notice{{background:#fff5dc;border-left:4px solid #d69a26;padding:12px 16px;border-radius:7px;margin:12px 0;font-weight:600}}
.kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}} .kpi{{background:var(--mint);border-radius:12px;padding:15px;display:flex;flex-direction:column;gap:4px}}
.kpi strong{{font-size:clamp(1.3rem,2.3vw,1.8rem);color:var(--green);overflow-wrap:anywhere}} .kpi span{{color:var(--muted)}} .kpi small{{font-size:.78rem;color:var(--muted)}} .caution{{background:#fff4e6}}
.flex{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} .bars p{{margin:12px 0 4px;display:flex;justify-content:space-between}} .track{{height:16px;background:#e0efe5;border-radius:12px;overflow:hidden}}
.fill{{height:100%;background:var(--green);border-radius:12px}}.fill.light{{background:#86c69c}} .advice{{background:var(--mint);padding:16px;border-radius:10px;border-left:4px solid var(--green)}}
.tablewrap{{overflow-x:auto;max-width:100%}}table{{width:100%;border-collapse:collapse;font-size:.89rem}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #e6eee8;vertical-align:top}}th{{background:#e9f4ec;white-space:nowrap}}.action{{min-width:230px;max-width:440px;overflow-wrap:anywhere}}.pill{{font-weight:700;border-radius:99px;padding:3px 9px;display:inline-block}}.rojo{{color:#a52222;background:#fde6e6}}.ambar{{color:#875900;background:#fff2ca}}.verde{{color:#186638;background:#dff5e6}}.sin_dato{{color:#535b54;background:#e7e9e7}}
.trendrow{{display:grid;grid-template-columns:45px minmax(0,1fr);align-items:center;gap:12px;margin:14px 0;padding-bottom:12px;border-bottom:1px solid var(--line)}}
.trendbars{{display:grid;gap:5px}}.trendline{{display:grid;grid-template-columns:76px minmax(0,1fr) 100px;gap:9px;align-items:center;font-size:.83rem}}
.trendlabel{{color:var(--muted)}}.trendline .track{{height:12px}}.trendline span:last-child{{text-align:right;font-variant-numeric:tabular-nums}}
.matrix table{{width:max-content;min-width:100%}}.matrix th,.matrix td{{padding:7px;text-align:center;font-size:.76rem}} .heat{{min-width:47px}}details{{border:1px solid var(--line);border-radius:10px;padding:14px;margin:10px 0}}summary{{cursor:pointer;font-weight:700;color:var(--green)}}footer{{text-align:center;padding:18px;color:var(--muted);font-size:.8rem}}
@media(max-width:750px){{.trendline{{grid-template-columns:56px minmax(0,1fr) 75px;gap:5px;font-size:.72rem}}.kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}.flex{{grid-template-columns:1fr}}section{{padding:16px}}}}
@media print{{header{{background:white!important;color:var(--green)!important;border-bottom:3px solid var(--green)}}header p{{color:var(--text)!important}}section{{break-inside:avoid;box-shadow:none}}details:not([open]){{display:none}}.tablewrap{{overflow:visible}}}}
</style></head><body><header><div style='font-size:.8rem;letter-spacing:.08em'>MLOps · MONITOREO DE CARTERA</div>
<h1>Tablero ejecutivo de cartera</h1><p>Periodo actual: {_txt(mes)} · Histórico: {_txt(reportes[0]['mes'])} a {_txt(reportes[-1]['mes'])}</p></header>
<main>{advertencia}<section><h2>1. ¿Cómo va el negocio?</h2><p class='muted'>Resultados agregados de los grupos reportados para {_txt(mes)}. Unidad monetaria no especificada en C3.</p><div class='kpis'>{kpis}</div></section>
<section><h2>2. ¿Cumplimos la ganancia esperada?</h2><div class='flex'><div>{comparacion}</div><div class='advice'><strong>Lectura ejecutiva y siguiente acción</strong><p>{_txt(decision)}</p></div></div></section>
<section><h2>3. Evolución de la ganancia · P7 a P12</h2><p class='muted'>Comparamos la ganancia real y esperada por periodo, en la misma escala. Unidades reportadas por C3.</p>{grafico_html}</section>
<section><h2>4. ¿Dónde actuar primero?</h2><p class='muted'>{_txt(prioridad_descripcion)}</p>{prioritarios}<p class='muted'>Esta es una priorización descriptiva; antes de intervenir deben revisarse las causas de la brecha.</p><details><summary>Ver resultados de los diez grupos</summary>{_tabla(grupos_rows, [('grupo','Grupo'),('clientes','Clientes'),('esperada','Ganancia esperada'),('real','Ganancia real'),('brecha','Brecha'),('tasa','Tasa venta')])}</details></section>
<section><h2>5. ¿Qué requiere atención?</h2><p><strong>{conteo['rojo']} alertas rojas</strong> · {conteo['ambar']} ámbar · {conteo['verde']} verdes · {conteo['sin_dato']} sin dato (periodo {_txt(mes)})</p>
{_indicadores(alertas) if alertas else '<p>No se reportaron alertas rojas ni ámbar en el periodo actual.</p>'}</section>
<section><h2>6. Seguimiento de alertas</h2><p class='muted'>Comparación de periodos. Los estados proceden del monitoreo; el tablero no recalcula umbrales.</p>
{_tabla(historial_rows, [('mes','Periodo'),('cumplimiento','Cumplimiento'),('rojo','Rojas'),('ambar','Ámbar')])}
<h3>Semáforos por modelo · {_txt(mes)}</h3>{_tabla(conteos_modelo, [('modelo','Modelo'),('rojo','Rojas'),('ambar','Ámbar'),('verde','Verdes'),('sin_dato','Sin dato')])}</section>
<section><h2>Anexo técnico · consultar cuando sea necesario</h2><p class='muted'>Información detallada para el equipo MLOps; no interfiere con la lectura ejecutiva.</p>
<details><summary>Indicadores técnicos del último periodo ({len(indicadores)})</summary>{_indicadores(indicadores)}</details>
<details><summary>Migración de grupos · matriz del último periodo</summary><p class='muted'>Cada celda muestra el porcentaje declarado por el monitoreo, desde el grupo de la fila al de la columna.</p>{_migracion(actual)}</details>
<details><summary>Histórico completo de indicadores ({len(todos)})</summary>{_tabla([{'mes':r['mes'],**i} for r in reportes for i in r['indicadores']], [('mes','Periodo'),('modelo','Modelo'),('nivel','Nivel'),('indicador','Indicador'),('valor','Valor'),('referencia','Referencia'),('estado','Estado'),('tipo','Tipo'),('accion','Acción')])}</details></section>
</main><footer>Generado {_txt(fecha)} · Reportes validados con contrato C3 · Estilo verde/blanco inspirado en URP, sin uso de logotipo oficial</footer></body></html>"""
    # Vista ejecutiva orientada a decisiones, generada desde JSON C3 validados.
    from .tablero_negocio import construir_tablero_negocio
    html = construir_tablero_negocio(reportes, html)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(html, encoding="utf-8")
    return salida

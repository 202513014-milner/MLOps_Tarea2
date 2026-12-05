"""Vista ejecutiva de la cartera MLOps basada exclusivamente en reportes C3.

No recalcula severidades: lee `estado` y `accion` publicados por monitoreo.
No confunde ganancia esperada con real ni presenta target pendiente como cero.
"""
from __future__ import annotations

from collections import Counter
from html import escape
from math import isfinite
from datetime import datetime

PALETA = {"data_drift": "Datos", "score_drift": "Scores", "performance": "Desempeño",
           "negocio": "Negocio", "operativo": "Operación"}
MODELOS = {"propension": "Propensión", "monto": "Monto", "fuga": "Fuga"}


def _t(v):
    return escape("—" if v is None else str(v), quote=True)


def _f(v):
    try:
        x = float(v)
        return x if isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _cantidad(v, dec=1):
    x = _f(v)
    return "—" if x is None else f"{x:,.{dec}f}"


def _millones(v):
    x = _f(v)
    return "Pendiente" if x is None else f"{x / 1_000_000:,.2f} M"


def _agregado(rep):
    gs = rep.get("grupos") or []
    if not gs:
        n = rep.get("negocio") or {}
        return _f(n.get("esperada_total")), _f(n.get("real_total"))
    ee = [_f(g.get("ganancia_esperada")) for g in gs]
    rr = [_f(g.get("ganancia_real")) for g in gs]
    esp = sum(ee) if all(x is not None for x in ee) else None
    rea = sum(rr) if all(x is not None for x in rr) else None
    return esp, rea


def _ultimo_observado(reportes):
    for r in reversed(reportes):
        e, real = _agregado(r)
        if e is not None and e > 0 and real is not None:
            return r, 100.0 * real / e
    return None, None


def _safe_id(v):
    return "".join(c for c in str(v) if c.isalnum() or c in "_-" )


def _tabla(filas, columnas):
    cabeza = "".join("<th>"+_t(h)+"</th>" for _,h in columnas)
    cuerpo = "".join("<tr>"+"".join("<td>"+_t(f.get(c))+"</td>" for c,_ in columnas)+"</tr>" for f in filas)
    return "<div class='scroll'><table><thead><tr>" + cabeza + "</tr></thead><tbody>" + (cuerpo or "<tr><td colspan='8'>Sin datos</td></tr>") + "</tbody></table></div>"


def _svg_tendencia(reportes):
    periodos = [(str(r.get("mes", "?")), *_agregado(r)) for r in reportes]
    if not periodos:
        return "<p>Sin histórico disponible.</p>"
    vals = [v for _,e,a in periodos for v in (e,a) if v is not None]
    vmax = max(vals or [1]) * 1.12
    w,h = 760,270
    left, right, top, bottom = 53, 21, 20, 43
    dx = (w-left-right) / max(1,len(periodos)-1)
    py = lambda y: top + (1 - y/vmax)*(h-top-bottom)
    px = lambda i: left + i*dx
    s = [f'<svg class="trend-svg" role="img" aria-label="Evolución de ganancia esperada y real" viewBox="0 0 {w} {h}">']
    for n in range(5):
        v = vmax*n/4
        y = py(v)
        s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="#e0eae4"/>')
        s.append(f'<text x="{left-9}" y="{y+4:.1f}" text-anchor="end" fill="#73867a" font-size="11">{v/1e6:.0f}M</text>')
    for i,(mes,e,a) in enumerate(periodos):
        s.append(f'<text x="{px(i):.1f}" y="{h-12}" text-anchor="middle" font-size="12" fill="#4a6555">{_t(mes.upper())}</text>')
    for key,color in ((1,'#187447'),(2,'#4c96a6')):
        points = []
        def flush():
            if len(points) >= 2:
                s.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>')
        for i,item in enumerate(periodos):
            v = item[key]
            if v is None:
                flush(); points=[]
            else:
                points.append(f'{px(i):.1f},{py(v):.1f}')
                s.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="4.5" fill="{color}" stroke="white" stroke-width="2"><title>{_t(item[0])}: {_cantidad(v,2)}</title></circle>')
        flush()
    s.append('</svg>')
    return ''.join(s)


def _nivel_estado(indicadores, nivel):
    cc=Counter(str(i.get('estado','sin_dato')) for i in indicadores if i.get('nivel')==nivel)
    if cc['rojo']: return 'rojo',f"{cc['rojo']} rojas"
    if cc['ambar']: return 'ambar',f"{cc['ambar']} ámbar"
    if cc['verde']: return 'verde','Sin alertas críticas'
    return 'sin_dato','Sin información'


def _riesgo_modelos(indicadores):
    tarjetas=[]
    for key, titulo in MODELOS.items():
        rows=[i for i in indicadores if i.get('modelo')==key]
        c=Counter(i.get('estado') for i in rows)
        clase='rojo' if c['rojo'] else 'ambar' if c['ambar'] else 'verde' if c['verde'] else 'sin_dato'
        descripcion = ('Revisión prioritaria de las señales del modelo' if c['rojo'] else
                       'Seguimiento preventivo de señales' if c['ambar'] else
                       'Sin alertas rojas ni ámbar registradas' if rows else 'No se registraron indicadores')
        tarjetas.append(f'<div class="model-card"><div class="model-top"><span>{_t(titulo)}</span><span class="pill {clase}">{_t(clase.replace("_", " "))}</span></div>'
                        f'<div class="model-count"><b>{c["rojo"]}</b> rojas <span>·</span> <b>{c["ambar"]}</b> ámbar</div><small>{_t(descripcion)}</small></div>')
    return ''.join(tarjetas)


def _acciones(indicadores, mes):
    # No inventar acciones ni umbrales; agrupar por modelo/nivel/estado.
    filtro=[i for i in indicadores if i.get('estado') in ('rojo','ambar')]
    prioridades=sorted(filtro,key=lambda i: (0 if i.get('estado')=='rojo' else 1,
                          0 if i.get('modelo')=='monto' else 1,
                          str(i.get('nivel')),str(i.get('indicador'))))
    grupos=[]; vistos=set()
    for i in prioridades:
        accion=str(i.get('accion') or '').strip()
        if not accion: continue
        llave=(i.get('modelo'),i.get('nivel'),i.get('estado'),accion)
        if llave in vistos:continue
        vistos.add(llave)
        relacionados=sum(1 for x in prioridades if (x.get('modelo'),x.get('nivel'),x.get('estado'),x.get('accion'))==llave)
        grupos.append((i,relacionados))
    if not grupos:
        return '<p>Sin acciones rojas o ámbar registradas para este período.</p>'
    partes=[]
    for i,n in grupos[:4]:
        titulo=f"{MODELOS.get(i.get('modelo'),str(i.get('modelo','Cartera')).capitalize())} · {PALETA.get(i.get('nivel'),i.get('nivel'))}"
        partes.append(f'<div class="action-row"><span class="pill {_safe_id(i.get("estado"))}">{_t(i.get("estado"))}</span><div><strong>{_t(titulo)}</strong>'
                      f'<small>{n} indicador(es) relacionados · período {_t(mes)}</small><p>{_t(i.get("accion"))}</p></div></div>')
    return ''.join(partes)


def _conclusiones(reportes):
    reciente=reportes[-1]
    mes=str(reciente.get('mes','?'))
    e,a=_agregado(reciente)
    obs,porcentaje=_ultimo_observado(reportes)
    rojas=sum(i.get('estado')=='rojo' for i in reciente.get('indicadores',[]))
    frases=[]
    if a is None:
        frases.append(f"{mes.upper()}: ganancia esperada de {_millones(e)}. El resultado real todavía no está disponible.")
    elif e:
        frases.append(f"En {mes.upper()}, la ganancia real equivale al {100*a/e:,.1f}% de la esperada.")
    if obs and obs is not reciente:
        frases.append(f"Último dato observado: {str(obs.get('mes')).upper()}, con cumplimiento de {porcentaje:,.1f}%.")
    if rojas:
        frases.append(f"En {mes.upper()} se registran {rojas} alertas rojas. Revisar las variables y los modelos afectados antes de aplicar los scores a nuevas campañas.")
    if len(reportes)>1:
        prev,_=_agregado(reportes[-2]);
        if e is not None and prev and abs(e/prev-1)>=0.3:
            frases.append(f"Variación de ganancia esperada frente al mes previo: {(e/prev-1)*100:+.1f}%. Revisar el volumen y perfil de clientes para identificar el motivo.")
    return ''.join(f'<p>{_t(x)}</p>' for x in frases)


def _grupos(rep):
    grupos=rep.get('grupos') or []
    completos=bool(grupos) and all(_f(g.get('ganancia_real')) is not None for g in grupos)
    filas=[]
    for g in grupos:
        e=_f(g.get('ganancia_esperada'))
        if e is None:continue
        real=_f(g.get('ganancia_real'))
        filas.append({'grupo':g.get('grupo'),'clientes':f"{int(g.get('clientes') or 0):,}",
                      'esperada':_cantidad(e,2),'real':_cantidad(real,2),'brecha':_cantidad(real-e if real is not None else None,2),
                      'tasa':_cantidad(100 * (_f(g.get('tasa_venta')) or 0),1)+'%', 'k':(real-e if real is not None else -e)})
    filas.sort(key=lambda x:x['k'] if completos else -_f(x['esperada'].replace(',','')))
    etiqueta=('Menor brecha de ganancia observada' if completos else 'Oportunidad esperada · priorización provisional')
    tabla=_tabla(filas[:5],[('grupo','Grupo'),('clientes','Clientes'),('esperada','Ganancia esperada'),('real','Ganancia real'),('tasa','Tasa de venta')])
    return f'<p class="sub">{_t(etiqueta)}. Se muestran hasta cinco grupos; el orden no equivale a aprobación automática de campaña.</p>'+tabla


def _tabla_metadatos(actual):
    """Presenta version y referencia de ejecucion, sin afirmar verificacion externa."""
    modelos = actual.get("modelos") or {}
    versiones = actual.get("versiones") or {}
    nombres = (("propension", "Propensión"), ("monto", "Monto"), ("fuga", "Fuga"))
    filas = []
    for clave, nombre in nombres:
        datos = modelos.get(clave) or {}
        if not isinstance(datos, dict):
            datos = {"version": datos}
        version = datos.get("version") or (versiones.get(clave) if isinstance(versiones, dict) else None)
        filas.append({
            "modelo": nombre,
            "version": version if version is not None else "No informada",
            "run_id": datos.get("run_id") or "No informado",
            "importancia": datos.get("metodo_importancia") or "No informado",
        })
    tabla = _tabla(filas, [
        ("modelo", "Modelo"),
        ("version", "Versión"),
        ("run_id", "Identificador de ejecución (run_id)"),
        ("importancia", "Importancia de variables"),
    ])
    return tabla + '<p class="note">Versiones e identificadores declarados en los reportes C3; validación de MLflow por separado.</p>'


def construir_tablero_negocio(reportes, html_original=None):
    """Construye HTML ejecutivo; reportes ya validados por generar() contra C3."""
    if not reportes: raise ValueError('Sin reportes para el tablero')
    actual=reportes[-1]; mes=str(actual.get('mes','?'))
    ind=actual.get('indicadores') or []
    ee,rr=_agregado(actual)
    ultimo, pct=_ultimo_observado(reportes)
    c=Counter(i.get('estado') for i in ind)
    tipo='DATOS SIMULADOS · DEMOSTRACIÓN' if any(r.get('simulado') is True for r in reportes) else 'DATOS DE MONITOREO · C3'
    codigo="""<style>
:root{--forest:#124a35;--green:#207c55;--ink:#18372b;--muted:#63796c;--border:#dfe9e2;--bg:#f4f8f5;--red:#b02c37;--amber:#9d6909;--cyan:#4c96a6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);font:14px/1.5 Segoe UI,system-ui,sans-serif;color:var(--ink)}
.hero{background:linear-gradient(110deg,#133d2d,#216847);color:white;padding:29px max(20px,calc((100% - 1200px)/2)) 31px}.hero small{color:#b9d9c9;font-size:11px;letter-spacing:.14em;font-weight:700}.hero h1{font-size:clamp(23px,3vw,35px);letter-spacing:-.04em;margin:7px 0 4px}.hero p{margin:0;color:#d9eae0}.tabs{display:flex;gap:10px;flex-wrap:wrap;margin:22px 0}.tabs a{padding:8px 13px;border:1px solid var(--border);background:white;border-radius:50px;color:var(--forest);font-weight:600;text-decoration:none;font-size:12px}.tabs a:hover{background:#eaf4ed}
main{max-width:1200px;margin:auto;padding:0 20px 55px}section{background:white;border:1px solid var(--border);border-radius:15px;padding:22px;margin:17px 0;box-shadow:0 4px 20px #17382608}h2{font-size:20px;letter-spacing:-.02em;margin:0 0 5px}h3{font-size:15px;margin:0 0 8px}.sub{font-size:12px;color:var(--muted);margin:2px 0 17px}.tag{display:inline-block;border-radius:50px;background:#e7f2ea;color:#226446;font-size:11px;padding:5px 10px;font-weight:700}.note{color:#6c8174;font-size:11px}.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin:17px 0}.metric{border:1px solid #deebe2;background:#f8fbf8;border-radius:12px;padding:17px;min-height:112px}.metric .key{font-size:12px;color:#567360}.metric strong{display:block;color:var(--forest);font-size:27px;letter-spacing:-.035em;margin:8px 0 3px}.metric small{font-size:11px;color:#718477}.metric.warning{background:#fffaf1;border-color:#f3e5ca}.metric.warning strong{color:#95620a}.two{display:grid;grid-template-columns:1.4fr 1fr;gap:15px}.legend{display:flex;gap:18px;font-size:12px;color:#536c5e}.dot{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:6px;background:var(--green)}.dot.real{background:var(--cyan)}.trend-svg{width:100%;height:auto;max-height:300px}.narrative{background:#eff7f1;padding:18px;border-left:4px solid #358354;border-radius:9px}.narrative p{font-size:13px;margin:9px 0}.model-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.model-card{padding:16px;border-radius:12px;border:1px solid var(--border);background:#fbfcfb}.model-top{display:flex;justify-content:space-between;align-items:center;font-weight:700}.model-count{margin:15px 0;color:#3b5446;font-size:14px}.model-count b{font-size:21px}.model-count span{margin:0 7px;color:#90a79b}.model-card small{color:#708376}.pill{display:inline-block;padding:4px 8px;font-size:11px;font-weight:700;border-radius:12px}.pill.rojo{color:#a52332;background:#fae9ec}.pill.ambar{color:#986506;background:#fff0cc}.pill.verde{color:#217449;background:#e1f5e8}.pill.sin_dato{color:#656a67;background:#edf0ed}.level-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:9px;margin-top:15px}.level{background:#f7faf7;border:1px solid var(--border);padding:12px;border-radius:9px;font-size:12px}.level strong{display:block;margin-top:5px;font-size:11px}.decision-grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}.action-row{display:flex;gap:10px;align-items:flex-start;padding:12px 0;border-bottom:1px solid var(--border)}.action-row strong{display:block;font-size:13px}.action-row small{display:block;font-size:11px;color:#789083}.action-row p{margin:7px 0 0;font-size:12px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:12px}th{background:#ecf5ee;text-align:left;color:#3a5c47}td,th{padding:10px;border-bottom:1px solid var(--border);vertical-align:top}td{overflow-wrap:anywhere}details{border:1px solid var(--border);border-radius:9px;padding:11px;margin:10px 0}summary{cursor:pointer;color:#176a43;font-weight:700}.tech-table{max-height:400px;overflow:auto}footer{text-align:center;padding:26px;font-size:11px;color:#728678}.notproven{background:#fff6de;border-left:3px solid #c39424;padding:10px 13px;border-radius:6px;font-size:12px}
@media(max-width:920px){.kpi-grid{grid-template-columns:repeat(2,1fr)}.two,.decision-grid{grid-template-columns:1fr}.level-grid{grid-template-columns:repeat(3,1fr)}}@media(max-width:580px){.model-grid,.level-grid,.kpi-grid{grid-template-columns:1fr 1fr}main{padding:0 12px 30px}.metric strong{font-size:22px}section{padding:15px}}@media print{.hero{background:white;color:#124a35;border-bottom:3px solid #124a35}.hero p,.hero small{color:#124a35}section{break-inside:avoid;box-shadow:none}.tabs{display:none}details:not([open]){display:none}}
</style>"""
    def card(name,value,caption,warning=False):
        return f'<div class="metric{" warning" if warning else ""}"><span class="key">{_t(name)}</span><strong>{_t(value)}</strong><small>{_t(caption)}</small></div>'
    cobertura= f'{str(ultimo.get("mes")).upper()} · {_cantidad(pct,1)}%' if ultimo else 'Pendiente'
    kpis=''.join([
        card(f'Ganancia esperada · {mes.upper()}',_millones(ee),'Estimación de la cartera'),
        card('Cumplimiento observado más reciente', cobertura,'Último mes con resultado observado'),
        card('Alertas rojas',str(c['rojo']),'Indicadores en estado rojo',c['rojo']>0),
        card('Ganancia real del período', _millones(rr) if rr is not None else 'Pendiente',f'Ganancia real en {mes.upper()}')])
    modelo=_riesgo_modelos(ind)
    levels=''.join(f'<div class="level">{_t(titulo)}<strong><span class="pill {_t(_nivel_estado(ind,nivel)[0])}">{_t(_nivel_estado(ind,nivel)[1])}</span></strong></div>' for nivel,titulo in PALETA.items())
    grupos=_grupos(actual)
    tabla_periodos=[]
    for r in reportes:
        e,real=_agregado(r)
        tabla_periodos.append({'periodo':str(r.get('mes','')).upper(),'esperada':_millones(e),'real':_millones(real),
            'cumpl':f'{100*real/e:.1f}%' if real is not None and e else 'No disponible',
            'rojas':sum(i.get('estado')=='rojo' for i in r.get('indicadores',[]))})
    tendencia=_svg_tendencia(reportes)
    acciones=_acciones(ind,mes)
    historial=_tabla(tabla_periodos,[('periodo','Mes'),('esperada','Esperada'),('real','Real'),('cumpl','Cumplimiento'),('rojas','Alertas rojas')])
    indicadores=_tabla([{'modelo':i.get('modelo'),'nivel':PALETA.get(i.get('nivel'),i.get('nivel')),
                      'indicador':i.get('indicador'),'valor':_cantidad(i.get('valor'),3) if _f(i.get('valor')) is not None else i.get('valor'),
                      'estado':i.get('estado'),'accion':i.get('accion')} for i in ind],
                      [('modelo','Modelo'),('nivel','Nivel'),('indicador','Indicador'),('valor','Valor'),('estado','Estado'),('accion','Acción')])
    nomigracion= '<p>La matriz de migración detallada permanece disponible en los JSON C3.</p>'
    advertencia= '<div class="notproven">Datos simulados: la vista es exclusivamente demostrativa, no debe usarse como evidencia real.</div>' if any(r.get('simulado') is True for r in reportes) else '<div class="notproven">Fuente: reportes mensuales de monitoreo P7-P12, estructurados conforme al contrato C3. Los reportes declaran ejecucion no simulada. Las versiones e identificadores de los modelos se incluyen en el detalle tecnico.</div>'
    result=f'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"/><title>Tablero ejecutivo de cartera · MLOps</title>{codigo}</head><body>
<header class="hero"><small>MLOPS · SEGUIMIENTO COMERCIAL</small><h1>Tablero ejecutivo de cartera</h1><p>Resultados de negocio y monitoreo de propensión, monto y fuga</p><p>Periodo actual: {_t(mes)} · Histórico: {_t(reportes[0].get('mes'))} a {_t(mes)} · <span class="tag">{_t(tipo)}</span></p></header>
<main><nav class="tabs"><a href="#resumen">Resumen</a><a href="#evolucion">Negocio</a><a href="#riesgos">Modelos</a><a href="#decisiones">Decisiones</a><a href="#tecnico">Anexo técnico</a></nav>
<section id="resumen"><h2>01. Indicadores principales</h2><p class="sub">Indicadores de P12 y último período con resultados observados. La ganancia corresponde a la definición utilizada en esta práctica.</p><div class="kpi-grid">{kpis}</div><div class="narrative"><strong>Principales resultados</strong>{_conclusiones(reportes)}</div></section>
<section id="evolucion"><h2>02. Evolución de resultados</h2><p class="sub">Comparación mensual de ganancia esperada y observada. Los períodos sin resultado real permanecen sin valor.</p><div class="two"><div><div class="legend"><span><i class="dot"></i>Esperada</span><span><i class="dot real"></i>Real observada</span></div>{tendencia}</div><div class="narrative"><strong>Criterios de análisis</strong><p>Comparar solo períodos con resultado real maduro. Variaciones en la ganancia esperada requieren revisar población, ofertas y scores; no son prueba automática de drift o causalidad.</p><p>La priorización se hace por ganancia esperada y los grupos existentes del contrato C3; no incorpora capacidad comercial, costos, tasas ni políticas de riesgo.</p></div></div><details><summary>Ver detalle mensual de resultados</summary>{historial}</details></section>
<section id="riesgos"><h2>03. Monitoreo de modelos</h2><p class="sub">Estados reportados por monitoreo para propensión, monto y fuga. Las alertas requieren revisión de sus causas.</p><div class="model-grid">{modelo}</div><h3 style="margin-top:22px">Cinco niveles de monitoreo · { _t(mes.upper()) }</h3><div class="level-grid">{levels}</div></section>
<section id="decisiones"><h2>04. Alertas y acciones de seguimiento</h2><p class="sub">Alertas con mayor prioridad y grupos de clientes a revisar antes de tomar decisiones de campaña.</p><div class="decision-grid"><div><h3>Indicadores que requieren atención</h3>{acciones}</div><div><h3>Grupos según ganancia esperada</h3>{grupos}</div></div></section>
<section id="tecnico"><h2>05. Detalle técnico y trazabilidad</h2><p class="sub">Indicadores detallados, seguimiento mensual y versiones de los modelos.</p>{advertencia}<details><summary>Semáforos por período</summary>{historial}</details><details><summary>Indicadores técnicos del último mes ({len(ind)})</summary><div class="tech-table">{indicadores}</div></details><details><summary>Metadatos de los modelos y ejecución</summary>{_tabla_metadatos(actual)}</details></section></main>
<footer>Generado {_t(datetime.now().strftime('%Y-%m-%d %H:%M'))} · Datos C3 · Modelo de negocio: P(toma) × monto estimado × (1 − P(fuga)) · No sustituye validación de campañas ni auditoría de MLflow/Airflow.</footer></body></html>'''
    return result

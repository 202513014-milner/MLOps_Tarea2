"""Pruebas del tablero final por niveles y de su análisis generado."""
import json
import re
from pathlib import Path

from src.cartera import tablero_vista
from src.cartera.comun import simulados

UMBRALES = {"psi": {"ambar": 0.10, "rojo": 0.25}, "volumen": {"referencia_filas": 1000, "ambar": 0.8, "rojo": 0.6}}


def _rep(mes, filas=1000, diag=None):
    r = {"mes": mes, "indicadores": [], "operativo": {"filas": filas}, "psi_variables": [],
         "diagnostico": diag or {"propension": {"caso": "todo_en_orden"}}}
    return r


def test_analisis_se_genera_del_diagnostico_y_marca_volumen_bajo():
    meses = [_rep("p1"), _rep("p2", filas=300, diag={"propension": {"caso": "concept_drift_temprano"},
                                                      "fuga": {"caso": "sin_target"}})]
    filas = tablero_vista.construir_analisis(meses, UMBRALES)
    nombres = [f[0] for f in filas]
    assert nombres == ["Propensión", "Fuga", "Datos de P2"]
    assert "challenger" in filas[0][3].lower()
    assert "Sin target maduro" in filas[1][1]
    assert "30 %" in filas[2][1]


def test_analisis_sin_alertas_mantiene_champion():
    filas = tablero_vista.construir_analisis([_rep("p1")], UMBRALES)
    assert filas == [["Propensión", "Sin drift de datos ni caída de desempeño en P1.",
                      "Sin alerta preventiva.", "Mantener el champion."]]


def test_generar_vista_escribe_html_con_datos_y_analisis(tmp_path):
    entrada = tmp_path / "entradas"
    entrada.mkdir()
    (entrada / "monitoreo_p7.json").write_text(json.dumps(simulados.monitoreo(mes="p7", seed=7)), encoding="utf-8")
    cfg = {"cartera_tablero": {"entrada": str(entrada), "salida": str(tmp_path / "salidas" / "t.html")},
           "cartera_monitoreo": UMBRALES}
    ruta = tablero_vista.generar_vista(cfg)
    assert ruta == tmp_path / "salidas" / "t_vista.html"
    html = ruta.read_text(encoding="utf-8")
    datos = json.loads(re.search(r"window.__DATA__=(.*?)</script>", html, re.S).group(1).replace("<\\/", "</"))
    assert datos["meses"][0]["mes"] == "p7"
    assert isinstance(datos["analisis"], list)
    assert "<!--DATOS-->" not in html


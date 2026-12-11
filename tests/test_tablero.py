"""Pruebas del tablero ejecutivo de cartera (contrato C3).

Ejecutar desde la raíz del repositorio:
    python -m pytest tests/test_tablero.py -v
"""
import json
from pathlib import Path

import pytest

from src.cartera import tablero
from src.cartera.comun import simulados


def _guardar(directorio: Path, reporte: dict, nombre="monitoreo_p7.json") -> Path:
    directorio.mkdir(parents=True, exist_ok=True)
    archivo = directorio / nombre
    archivo.write_text(json.dumps(reporte, ensure_ascii=False), encoding="utf-8")
    return archivo


def _config_local(tmp_path):
    return {"cartera_tablero": {
        "entrada": str(tmp_path / "entradas"),
        "salida": str(tmp_path / "salidas" / "tablero.html"),
    }}


def test_json_c3_valido_genera_html_con_negocio_y_alertas(tmp_path):
    cfg = _config_local(tmp_path)
    reporte = simulados.monitoreo(mes="p7", seed=7)
    # Forzamos una alerta conocida para comprobar que aparezca su acción.
    reporte["indicadores"][0].update(estado="rojo", accion="Revisar deriva del modelo")
    _guardar(Path(cfg["cartera_tablero"]["entrada"]), reporte)

    salida = tablero.generar(cfg)
    assert salida == Path(cfg["cartera_tablero"]["salida"])
    assert salida.is_file()
    html = salida.read_text(encoding="utf-8")
    assert "Tablero ejecutivo de cartera" in html
    assert "Ganancia esperada" in html
    assert "Ganancia real" in html
    assert "Revisar deriva del modelo" in html
    assert "DATOS SIMULADOS" in html


def test_faltan_campos_obligatorios_c3(tmp_path):
    cfg = _config_local(tmp_path)
    reporte = simulados.monitoreo()
    del reporte["indicadores"][0]["indicador"]
    _guardar(Path(cfg["cartera_tablero"]["entrada"]), reporte)
    with pytest.raises(ValueError, match="C3 inválido"):
        tablero.generar(cfg)
    assert not Path(cfg["cartera_tablero"]["salida"]).exists()


def test_alerta_roja_sin_accion_no_se_publica(tmp_path):
    cfg = _config_local(tmp_path)
    reporte = simulados.monitoreo()
    reporte["indicadores"][0].update(estado="rojo", accion="")
    _guardar(Path(cfg["cartera_tablero"]["entrada"]), reporte)
    with pytest.raises(ValueError, match="C3 inválido"):
        tablero.generar(cfg)
    assert not Path(cfg["cartera_tablero"]["salida"]).exists()


@pytest.mark.parametrize("crear_carpeta", [False, True])
def test_sin_json_informa_error_controlado(tmp_path, crear_carpeta):
    cfg = _config_local(tmp_path)
    entrada = Path(cfg["cartera_tablero"]["entrada"])
    if crear_carpeta:
        entrada.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        tablero.generar(cfg)


def test_orden_numerico_periodos_y_ultimo_mes(tmp_path):
    cfg = _config_local(tmp_path)
    entrada = Path(cfg["cartera_tablero"]["entrada"])
    _guardar(entrada, simulados.monitoreo(mes="p9", seed=9), "monitoreo_p9.json")
    _guardar(entrada, simulados.monitoreo(mes="p10", seed=10), "monitoreo_p10.json")
    salida = tablero.generar(cfg)
    html = salida.read_text(encoding="utf-8")
    assert "Periodo actual: p10" in html
    assert "Histórico: p9 a p10" in html


def test_config_completa_respeta_ruta_de_reportes(tmp_path, monkeypatch):
    # Simula exclusivamente la resolución de rutas del entorno, sin usar carpetas reales.
    base_reportes = tmp_path / "reports_simulados"
    entrada = base_reportes / "data"
    _guardar(entrada, simulados.monitoreo(mes="p12", seed=12))
    monkeypatch.setattr(tablero, "dir_reportes", lambda cfg: base_reportes)
    monkeypatch.setattr(tablero, "es_simulado", lambda cfg: True)
    cfg = {
        "cartera": {"reportes_dir": "reports"},
        "cartera_inferencia": {"usar_simulados": True},
        "cartera_tablero": {"salida": "reports/tablero_cartera.html"},
    }
    salida = tablero.generar(cfg)
    assert salida == base_reportes / "tablero_cartera.html"
    assert salida.is_file()
    assert "DATOS SIMULADOS" in salida.read_text(encoding="utf-8")


def test_modo_real_rechaza_json_simulado(tmp_path, monkeypatch):
    base_reportes = tmp_path / "reports_reales"
    _guardar(base_reportes / "data", simulados.monitoreo())
    monkeypatch.setattr(tablero, "dir_reportes", lambda cfg: base_reportes)
    monkeypatch.setattr(tablero, "es_simulado", lambda cfg: False)
    cfg = {
        "cartera": {"reportes_dir": "reports"},
        "cartera_inferencia": {"usar_simulados": False},
        "cartera_tablero": {"salida": str(tmp_path / "tablero_real.html")},
    }
    with pytest.raises(ValueError, match="no puede usar reportes simulados"):
        tablero.generar(cfg)
    assert not (tmp_path / "tablero_real.html").exists()

def test_tablero_ignora_decision_d20(tmp_path):
    cfg = _config_local(tmp_path)
    entrada = Path(cfg["cartera_tablero"]["entrada"])
    _guardar(
        entrada,
        simulados.monitoreo(mes="p8", seed=8),
        "monitoreo_p8.json",
    )
    (entrada / "decision_d20_p8.json").write_text(
        json.dumps({"mes": "p8", "gatillo": "preparar_challenger"}),
        encoding="utf-8",
    )
    salida = tablero.generar(cfg)
    assert salida.is_file()

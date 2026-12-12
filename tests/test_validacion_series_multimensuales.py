import json

import pandas as pd
import pytest

from src.cartera import monitoreo
from src.cartera.comun.datos import validar_serie_mensual



def _crear_extrac(ruta, mes, columnas_extra=()):
    datos = {
        "key_value": ["cliente-a"],
        "partition": [mes],
        "p_fecinformacion": [20250101],
        "target": [1],
    }
    datos.update({columna: [1] for columna in columnas_extra})
    pd.DataFrame(datos).to_csv(ruta, index=False)


def test_serie_mensual_acepta_meses_contiguos(tmp_path):
    _crear_extrac(tmp_path / "p7_extrac.csv", "p7")
    _crear_extrac(tmp_path / "p8_extrac.csv", "p8")

    assert validar_serie_mensual(tmp_path, [7, 8]) == ["p7", "p8"]


def test_serie_mensual_rechaza_hueco_en_archivos_disponibles(tmp_path):
    _crear_extrac(tmp_path / "p7_extrac.csv", "p7")
    _crear_extrac(tmp_path / "p9_extrac.csv", "p9")

    with pytest.raises(ValueError, match="meses faltantes"):
        validar_serie_mensual(tmp_path, ["p7", "p9"])


def test_serie_mensual_rechaza_hueco_en_meses_solicitados(tmp_path):
    _crear_extrac(tmp_path / "p7_extrac.csv", "p7")
    _crear_extrac(tmp_path / "p8_extrac.csv", "p8")

    with pytest.raises(ValueError, match="meses faltantes"):
        validar_serie_mensual(tmp_path, ["p7", "p9"])


def test_serie_mensual_rechaza_mes_solicitado_ausente(tmp_path):
    _crear_extrac(tmp_path / "p7_extrac.csv", "p7")

    with pytest.raises(FileNotFoundError, match="Faltan meses solicitados"):
        validar_serie_mensual(tmp_path, ["p7", "p8"])


def test_obtener_referencia_valida_serie_antes_de_reusar_cache(tmp_path, monkeypatch):
    ruta_cache = tmp_path / "referencia.json"
    ruta_cache.write_text(
        json.dumps({"formato": 4, "versiones": {"propension": "1"}, "meses_score": ["p6"]}),
        encoding="utf-8",
    )
    cfg = {
        "input_dir": str(tmp_path / "datos"),
        "cartera_monitoreo": {
            "referencia_meses": ["p1", "p2"],
            "meses_referencia_score": ["p6"],
        },
    }
    modelos = {"propension": (None, {"version": "1"})}
    monkeypatch.setattr(monitoreo.io, "dir_salida", lambda _cfg: tmp_path)

    def rechazar_serie(_input_dir, _meses):
        raise ValueError("serie inválida detectada antes de usar caché")

    monkeypatch.setattr(monitoreo.datos, "validar_serie_mensual", rechazar_serie)
    with pytest.raises(ValueError, match="serie inválida detectada antes de usar caché"):
        monitoreo.obtener_referencia(cfg, modelos)

def test_obtener_referencia_valida_serie_antes_de_reusar_cache(tmp_path, monkeypatch):
    ruta_cache = tmp_path / "referencia.json"
    ruta_cache.write_text(
        json.dumps({
            "formato": 4,
            "versiones": {"propension": "1"},
            "meses_score": ["p6"],
        }),
        encoding="utf-8",
    )
    cfg = {
        "input_dir": str(tmp_path / "datos"),
        "cartera_monitoreo": {
            "referencia_meses": ["p1", "p2"],
            "meses_referencia_score": ["p6"],
        },
    }
    modelos = {"propension": (None, {"version": "1"})}
    monkeypatch.setattr(monitoreo.io, "dir_salida", lambda _cfg: tmp_path)

    def rechazar_serie(_input_dir, _meses):
        raise ValueError("serie inválida detectada antes de usar caché")

    monkeypatch.setattr(monitoreo.datos, "validar_serie_mensual", rechazar_serie)
    with pytest.raises(ValueError, match="serie inválida detectada antes de usar caché"):
        monitoreo.obtener_referencia(cfg, modelos)
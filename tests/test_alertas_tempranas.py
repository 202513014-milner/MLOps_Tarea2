"""Pruebas de C4: alertas tempranas derivadas del monitoreo C3."""
import json

import pytest

from src.cartera import alertas
from src.cartera.comun import contratos


def _ind(modelo, indicador, estado, tipo="temprana", nivel="score_drift", valor=0.3, ref=0.1, limite=0.25,
         accion="Revisar"):
    return {"modelo": modelo, "nivel": nivel, "indicador": indicador, "segmento": "total", "valor": valor,
            "referencia": ref, "estado": estado, "tipo": tipo, "accion": accion, "limite_rojo": limite}


def _rep():
    return {"mes": "p8", "simulado": False, "migracion": [], "grupos": [], "indicadores": [
        _ind("fuga", "psi_score", "rojo"),
        _ind("monto", "mae", "ambar", tipo="directo", nivel="performance"),
        _ind("propension", "auc", "verde", accion=""),
        _ind("cartera", "duracion", "sin_dato", nivel="operativo", accion=""),
        _ind("fuga", "psi_score", "ambar", tipo="preventiva"),
    ]}


def test_solo_ambar_y_rojo_con_severidad():
    doc = alertas.derivar_alertas(_rep())
    assert doc["periodo"] == "p8" and doc["fuente"] == "monitoreo_p8.json"
    assert doc["n_alertas"] == 3
    assert doc["resumen"] == {"alta": 1, "media": 2}
    assert doc["alertas"][0]["severidad"] == "alta"
    assert all(a["severidad"] in {"alta", "media"} for a in doc["alertas"])


def test_campos_vienen_de_c3_sin_recalcular():
    doc = alertas.derivar_alertas(_rep())
    rojo = doc["alertas"][0]
    assert rojo["modelo"] == "fuga" and rojo["indicador"] == "psi_score"
    assert rojo["valor_observado"] == 0.3 and rojo["referencia"] == 0.1
    assert rojo["umbral_aplicado"] == 0.25 and rojo["accion_recomendada"] == "Revisar"
    assert rojo["fuente_config"] == "config/config.yaml#cartera_monitoreo"
    preventiva = next(a for a in doc["alertas"] if a["tipo"] == "preventiva")
    assert "Tendencia" in preventiva["motivo"]


def test_sin_alertas_produce_documento_vacio_valido():
    rep = _rep()
    rep["indicadores"] = [i for i in rep["indicadores"] if i["estado"] in ("verde", "sin_dato")]
    doc = alertas.derivar_alertas(rep)
    assert doc["n_alertas"] == 0 and doc["alertas"] == []


def test_validador_rechaza_alerta_sin_accion():
    doc = alertas.derivar_alertas(_rep())
    doc["alertas"][0]["accion_recomendada"] = ""
    with pytest.raises(ValueError):
        contratos.validar_alertas(doc)


def test_generar_alertas_escribe_junto_al_monitoreo(tmp_path, monkeypatch):
    monkeypatch.setattr(alertas.io, "dir_monitoreo", lambda cfg: tmp_path)
    (tmp_path / "monitoreo_p8.json").write_text(json.dumps(_rep()), encoding="utf-8")
    ruta = alertas.generar_alertas({}, "p8")
    assert ruta.name == "alertas_tempranas_p8.json"
    assert json.loads(ruta.read_text(encoding="utf-8"))["n_alertas"] == 3

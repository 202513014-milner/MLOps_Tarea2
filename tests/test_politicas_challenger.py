import yaml
from src.cartera.politicas_challenger import evaluar_gatillo


def cfg():
    return yaml.safe_load(open("config/config.yaml", encoding="utf8"))


def ind(modelo, indicador, estado, valor=0.1, tipo="directo", nivel="performance"):
    return {"modelo": modelo, "indicador": indicador, "estado": estado,
            "valor": valor, "tipo": tipo, "nivel": nivel}


def test_principal_rojo_activa():
    r = {"mes": "p8", "indicadores": [ind("propension", "caida_auc", "rojo")]}
    assert evaluar_gatillo(r, cfg())["resultados"]["propension"]["gatillo_activado"]


def test_dos_directos_rojos_distintos_activan():
    r = {"mes": "p8", "indicadores": [ind("propension", "calibracion", "rojo"),
            ind("propension", "relacion_target", "rojo")]}
    assert evaluar_gatillo(r, cfg())["resultados"]["propension"]["gatillo_activado"]


def test_dos_alertas_de_la_misma_clase_no_activan():
    r = {"mes": "p8", "indicadores": [ind("monto", "relacion_target", "rojo"),
            ind("monto", "relacion_target", "rojo")]}
    assert not evaluar_gatillo(r, cfg())["resultados"]["monto"]["gatillo_activado"]


def test_sin_target_no_activa_fuga():
    r = {"mes": "p12", "indicadores": [ind("fuga", "caida_auc", "sin_dato", None),
           ind("fuga", "psi_score", "rojo", tipo="temprana", nivel="score_drift")]}
    x = evaluar_gatillo(r, cfg())["resultados"]["fuga"]
    assert not x["gatillo_activado"] and not x["target_maduro"]


def test_preventivas_no_activan():
    r = {"mes": "p12", "indicadores": [ind("propension", "caida_auc", "verde"),
         ind("propension", "psi_score", "rojo", tipo="preventiva", nivel="score_drift")]}
    assert not evaluar_gatillo(r, cfg())["resultados"]["propension"]["gatillo_activado"]

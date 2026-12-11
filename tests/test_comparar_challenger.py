import copy
import pytest
import pandas as pd
from src.cartera.cohortes import huella_cohorte
import yaml
from src.cartera.comparar_challenger import comparar_challenger


@pytest.fixture
def cfg():
    with open('config/config.yaml', encoding='utf8') as f:
        return yaml.safe_load(f)


def mod(version, rows):
    return {"version": version, "run_id": f"run_{version}", "periodos": rows}


def corte(mes, n=200, **metricas):
    clientes = pd.DataFrame({
        "partition": [mes] * n,
        "key_value": [str(i) for i in range(n)],
    })
    return {"mes": mes, "n": n,
            "cohorte_hash": huella_cohorte(clientes),
            "evaluacion_oot": True,
            "target_maduro": True, **metricas}


def test_propension_aprueba_dos_oot(cfg):
    a = mod(1, [corte('p9', auc=.84), corte('p10', auc=.85)])
    b = mod(2, [corte('p9', auc=.85, oe=1.03), corte('p10', auc=.86, oe=.98)])
    r = comparar_challenger('propension', a, b, cfg)
    assert r['decision'] == 'pendiente_aprobacion'
    assert not r['alias_champion_modificado']


def test_propension_rechaza_mejora_insuficiente(cfg):
    a = mod(1, [corte('p9', auc=.84), corte('p10', auc=.85)])
    b = mod(2, [corte('p9', auc=.844, oe=1), corte('p10', auc=.86, oe=1)])
    assert comparar_challenger('propension', a, b, cfg)['decision'] == 'rechazado'


def test_monto_aprueba_reduccion_uno_por_ciento(cfg):
    a = mod(1, [corte('p9', mae=1500), corte('p10', mae=1500)])
    b = mod(2, [corte('p9', mae=1480), corte('p10', mae=1480)])
    assert comparar_challenger('monto', a, b, cfg)['decision'] == 'pendiente_aprobacion'


def test_monto_rechaza_mejora_pequena(cfg):
    a = mod(1, [corte('p9', mae=1500)])
    b = mod(2, [corte('p9', mae=1490)])
    assert comparar_challenger('monto', a, b, cfg)['decision'] == 'rechazado'


def test_fuga_sin_margen_no_promueve(cfg):
    a = mod(4, [corte('p9', captura_interes=.5, auc=.75)])
    b = mod(5, [corte('p9', captura_interes=.6, auc=.77, oe=1)])
    config = copy.deepcopy(cfg)
    config['cartera_challenger']['aceptacion']['fuga']['mejora_minima_negocio'] = None
    assert comparar_challenger('fuga', a, b, config)['motivo'] == 'politica_incompleta'


def test_fuga_exige_un_punto_porcentual_absoluto(cfg):
    assert cfg['cartera_challenger']['aceptacion']['fuga']['mejora_minima_negocio'] == 0.01
    a = mod(4, [corte('p9', captura_interes=.600, auc=.75)])
    poca = mod(5, [corte('p9', captura_interes=.605, auc=.76, oe=1)])
    assert comparar_challenger('fuga', a, poca, cfg)['decision'] == 'rechazado'
    suficiente = mod(5, [corte('p9', captura_interes=.615, auc=.76, oe=1)])
    assert comparar_challenger('fuga', a, suficiente, cfg)['decision'] == 'pendiente_aprobacion'


def test_rechaza_periodos_distintos(cfg):
    a = mod(1, [corte('p9', mae=1500)])
    b = mod(2, [corte('p10', mae=1400)])
    with pytest.raises(ValueError, match='mismos períodos'):
        comparar_challenger('monto', a, b, cfg)


def test_rechaza_targets_inmaduros(cfg):
    a = mod(1, [corte('p10', auc=.75)])
    b = mod(2, [corte('p10', auc=.77, oe=1)])
    b['periodos'][0]['target_maduro'] = False
    with pytest.raises(ValueError, match='Target no maduro'):
        comparar_challenger('fuga', a, b, cfg)


def test_rechaza_poblaciones_distintas(cfg):
    a = mod(1, [corte('p9', mae=1500, n=200)])
    b = mod(2, [corte('p9', mae=1400, n=199)])
    with pytest.raises(ValueError, match='Poblaciones'):
        comparar_challenger('monto', a, b, cfg)


def test_fuga_lee_umbral_oe_desde_config(cfg):
    a = mod(4, [corte('p9', captura_interes=.50, auc=.75)])
    b = mod(5, [corte('p9', captura_interes=.60, auc=.77, oe=1.10)])

    config = copy.deepcopy(cfg)
    politica = config['cartera_challenger']['aceptacion']['fuga']
    politica['mejora_minima_negocio'] = .005

    politica['ratio_oe_min'] = .95
    politica['ratio_oe_max'] = 1.05
    assert comparar_challenger('fuga', a, b, config)['decision'] == 'rechazado'

    politica['ratio_oe_max'] = 1.15
    assert comparar_challenger('fuga', a, b, config)['decision'] == 'pendiente_aprobacion'

    del politica['ratio_oe_min']
    del politica['ratio_oe_max']
    assert comparar_challenger('fuga', a, b, config)['decision'] == 'pendiente_aprobacion'

def test_rechaza_huellas_diferentes(cfg):
    a = mod(1, [corte("p9", mae=1500)])
    b = mod(2, [corte("p9", mae=1400)])
    otros = pd.DataFrame({
        "partition": ["p9"] * 200,
        "key_value": [str(i + 1000) for i in range(200)],
    })
    b["periodos"][0]["cohorte_hash"] = huella_cohorte(otros)
    with pytest.raises(ValueError, match="Cohortes diferentes"):
        comparar_challenger("monto", a, b, cfg)


def test_rechaza_huella_ausente(cfg):
    a = mod(1, [corte("p9", mae=1500)])
    b = mod(2, [corte("p9", mae=1400)])
    del b["periodos"][0]["cohorte_hash"]
    with pytest.raises(ValueError, match="Huella de cohorte ausente"):
        comparar_challenger("monto", a, b, cfg)


def test_rechaza_formato_huella_invalido(cfg):
    a = mod(1, [corte("p9", mae=1500)])
    b = mod(2, [corte("p9", mae=1400)])
    b["periodos"][0]["cohorte_hash"] = "hash_invalido"
    with pytest.raises(ValueError, match="Formato SHA-256"):
        comparar_challenger("monto", a, b, cfg)

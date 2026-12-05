import numpy as np

from src.fuga import pipeline as fp


def test_cortes_temporales_respetan_el_rezago():
    cfg = fp.cargar_config()
    assert fp.cortes(cfg) == [(["p1"], "p4"), (["p1", "p2"], "p5"), (["p1", "p2", "p3"], "p6")]
    for entrenan, valida in fp.cortes(cfg):
        assert max(int(m[1:]) for m in entrenan) <= int(valida[1:]) - 3
        assert not set(entrenan + [valida]) & set(cfg["backtest_meses"])


def test_captura_de_interes():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([.9, .8, .1, .2, .3])
    assert fp.captura_interes(y, s, np.array([30., 99., 10., 1., 1.]), 0.2) == 0.75


def test_corrida_reducida_es_modo_prueba():
    assert not fp.cargar_config()["modo_prueba"]
    assert fp.cargar_config(n_trials=1)["modo_prueba"]
    assert fp.cargar_config(sample_fraction=0.1)["modo_prueba"]


def test_variables_seleccionadas_validas():
    cfg = fp.cargar_config()
    v = cfg["variables"]
    prohibidas = set(fp.datos.COLUMNAS_FUTURAS) | set(cfg["cartera"]["no_features"])
    prohibidas |= set(cfg["cartera_entrenamiento"]["duplicadas_descartar"])
    assert len(v) == len(set(v)) == 10 and not set(v) & prohibidas

from src.cartera import monitoreo as mo

CM = {"volumen": {"referencia_filas": 1000, "ambar": 0.80, "rojo": 0.60}}


def _prev(filas):
    return {"operativo": {"filas": filas}}


def test_volumen_normal_es_verde():
    i, _ = mo.volumen(CM, 1020, [])
    assert i["estado"] == "verde"


def test_volumen_ambar_y_rojo_por_caida():
    assert mo.volumen(CM, 700, [])[0]["estado"] == "ambar"
    assert mo.volumen(CM, 320, [])[0]["estado"] == "rojo"


def test_subida_no_alerta():
    assert mo.volumen(CM, 1340, [])[0]["estado"] == "verde"


def test_referencia_movil_solo_contexto():
    i, movil = mo.volumen(CM, 1000, [_prev(900), _prev(1000), _prev(1100), _prev(1200)])
    assert movil == 1100 and i["estado"] == "verde"

import pandas as pd
import pytest

from src.cartera.comun import contratos, datos, simulados


def _csv(tmp_path, nombre, **cols):
    pd.DataFrame(cols).to_csv(tmp_path / nombre, index=False)


def test_union_y_sin_fuga(tmp_path):
    llaves = {"key_value": ["a", "b"], "partition": ["p13", "p13"]}
    _csv(tmp_path, "p13_extrac.csv", **llaves,
     p_fecinformacion=[20260101, 20260101], target=[1, 0], monto=[1, 2])
    _csv(tmp_path, "p13_data_extra.csv", **llaves, cem_cuota_max=[3, 4])
    _csv(tmp_path, "p13_targets_extra.csv", **llaves, cancela_3m=[1, None])
    assert datos.meses_disponibles(tmp_path) == ["p13"]
    assert len(datos.cargar_particion(tmp_path, 13)) == 2
    inferencia = datos.cargar_particion(tmp_path, "p13", con_targets=False)
    assert not {"target", "cancela_3m"} & set(inferencia)
    assert "cem_cuota_max" in inferencia


def test_llave_sin_pareja_falla(tmp_path):
    _csv(tmp_path, "p1_extrac.csv",
     key_value=["a", "b"], partition=["p1", "p1"],
     p_fecinformacion=[20250101, 20250101], target=[0, 1])
    _csv(tmp_path, "p1_data_extra.csv", key_value=["a"], partition=["p1"], x=[1])
    with pytest.raises(ValueError):
        datos.cargar_particion(tmp_path, 1)


def test_simulados_cumplen_contratos():
    contratos.validar_scores(simulados.scores())
    contratos.validar_monitoreo(simulados.monitoreo())
    contratos.validar_modelo(simulados.ModeloSimulado("regresion"))


def test_ganancia_mal_calculada_falla():
    s = simulados.scores()
    s["ganancia_esperada"] += 1
    with pytest.raises(ValueError):
        contratos.validar_scores(s)

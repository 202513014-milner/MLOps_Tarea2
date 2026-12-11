"""La entrada de D21 de fuga trae lo que exige comparar_challenger."""
import json

import pandas as pd
import pytest

from scripts.entrada_d21_fuga import construir_entrada
from src.cartera.cohortes import huella_cohorte

CFG = {"train_meses": ["p1", "p2"], "business_metric": {"top_fraction": 0.20}}


def _df(mes, n):
    return pd.DataFrame({"partition": [mes] * n, "key_value": list(range(n))})


def _fila(mes, n, **extra):
    return {"mes": mes, "n": n, "auc": 0.76, "tasa_real": 0.12, "prob_media": 0.13,
            "captura_top_20": 0.66, **extra}


def _run(tmp_path, filas):
    (tmp_path / "register_champion.json").write_text(json.dumps(
        {"registro": "cartera-fuga", "alias": "champion", "version": "4", "run_id": "abc"}), encoding="utf-8")
    (tmp_path / "backtesting.json").write_text(json.dumps({"meses": filas}), encoding="utf-8")
    return tmp_path


def test_recalcula_huella_desde_dataset_si_falta(tmp_path):
    run = _run(tmp_path, [_fila("p7", 5)])
    entrada = construir_entrada(run, CFG, dataset={"p7": _df("p7", 5)})
    p = entrada["periodos"][0]
    assert entrada["version"] == "4" and entrada["run_id"] == "abc"
    assert p["cohorte_hash"] == huella_cohorte(_df("p7", 5))
    assert p["evaluacion_oot"] is True and p["target_maduro"] is True
    assert p["captura_interes"] == 0.66
    assert p["oe"] == pytest.approx(0.12 / 0.13)


def test_usa_huella_del_backtesting_si_existe(tmp_path):
    h = huella_cohorte(_df("p7", 3))
    run = _run(tmp_path, [_fila("p7", 3, cohorte_hash=h)])
    assert construir_entrada(run, CFG)["periodos"][0]["cohorte_hash"] == h


def test_rechaza_mes_de_entrenamiento(tmp_path):
    run = _run(tmp_path, [_fila("p2", 3)])
    with pytest.raises(ValueError, match="no es OOT"):
        construir_entrada(run, CFG, dataset={"p2": _df("p2", 3)})


def test_rechaza_dataset_que_no_cuadra_con_backtesting(tmp_path):
    run = _run(tmp_path, [_fila("p7", 5)])
    with pytest.raises(ValueError, match="filas"):
        construir_entrada(run, CFG, dataset={"p7": _df("p7", 4)})

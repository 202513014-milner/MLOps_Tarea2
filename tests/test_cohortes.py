import pandas as pd
import pytest

from src.cartera.cohortes import huella_cohorte


def test_misma_cohorte_distinto_orden():
    a = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": ["101", "102"],
    })
    b = a.iloc[::-1].copy()
    assert huella_cohorte(a) == huella_cohorte(b)


def test_clientes_diferentes_generan_huellas_distintas():
    a = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": ["101", "102"],
    })
    b = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": ["101", "103"],
    })
    assert huella_cohorte(a) != huella_cohorte(b)


def test_rechaza_llaves_duplicadas():
    df = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": ["101", "101"],
    })
    with pytest.raises(ValueError, match="duplicadas"):
        huella_cohorte(df)


def test_rechaza_identificadores_nulos():
    df = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": ["101", None],
    })
    with pytest.raises(ValueError, match="nulos"):
        huella_cohorte(df)


def test_rechaza_cohorte_vacia():
    df = pd.DataFrame(columns=["partition", "key_value"])
    with pytest.raises(ValueError, match="vacía"):
        huella_cohorte(df)

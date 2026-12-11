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



def test_normaliza_identificadores_numericos():
    enteros = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": [101, 102],
    })
    decimales = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": [101.0, 102.0],
    })
    assert huella_cohorte(enteros) == huella_cohorte(decimales)



def test_conserva_ceros_iniciales():
    a = pd.DataFrame({
        "partition": ["p9"],
        "key_value": ["00101"],
    })
    b = pd.DataFrame({
        "partition": ["p9"],
        "key_value": [101],
    })
    assert huella_cohorte(a) != huella_cohorte(b)


def test_rechaza_duplicados_tras_normalizar():
    df = pd.DataFrame({
        "partition": ["p9", "p9"],
        "key_value": pd.Series([101, 101.0], dtype=object),
    })
    with pytest.raises(ValueError, match="duplicadas"):
        huella_cohorte(df)


def test_rechaza_identificador_decimal_no_entero():
    df = pd.DataFrame({
        "partition": ["p9"],
        "key_value": [101.5],
    })
    with pytest.raises(ValueError, match="no entero"):
        huella_cohorte(df)

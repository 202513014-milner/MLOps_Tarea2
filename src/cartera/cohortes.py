"""Identidad reproducible de cohortes para comparaciones D21."""
import hashlib
import json
import math
import numbers

import pandas as pd


def normalizar_identificador(valor) -> str:
    """Normaliza IDs numericos sin modificar los IDs de texto."""
    if isinstance(valor, str):
        return valor
    if isinstance(valor, bool):
        raise ValueError("Identificador booleano no valido")
    if isinstance(valor, numbers.Integral):
        return str(int(valor))
    if isinstance(valor, numbers.Real):
        numero = float(valor)
        if not math.isfinite(numero) or not numero.is_integer():
            raise ValueError("Identificador numerico no entero o no finito")
        if abs(numero) > 2**53:
            raise ValueError("Identificador numerico fuera de rango seguro")
        return str(int(numero))
    raise ValueError("Tipo de identificador no admitido")


def huella_cohorte(df: pd.DataFrame) -> str:
    """SHA-256 del conjunto ordenado de llaves (partition, key_value)."""
    columnas = ["partition", "key_value"]
    if not all(col in df.columns for col in columnas):
        raise ValueError("Faltan columnas de identidad de cohorte")
    llaves = df[columnas]
    if llaves.empty or llaves.isna().any().any():
        raise ValueError("Cohorte vacía o con identificadores nulos")
    pares = [
        [str(partition), normalizar_identificador(key_value)]
        for partition, key_value in llaves.itertuples(index=False, name=None)
    ]
    if len({tuple(par) for par in pares}) != len(pares):
        raise ValueError("Cohorte con llaves duplicadas tras normalizacion")
    pares.sort()
    contenido = json.dumps(pares, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(contenido.encode("utf-8")).hexdigest()

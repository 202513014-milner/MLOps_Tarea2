"""Identidad reproducible de cohortes para comparaciones D21."""
import hashlib
import json

import pandas as pd


def huella_cohorte(df: pd.DataFrame) -> str:
    """SHA-256 del conjunto ordenado de llaves (partition, key_value)."""
    columnas = ["partition", "key_value"]
    if not all(col in df.columns for col in columnas):
        raise ValueError("Faltan columnas de identidad de cohorte")
    llaves = df[columnas]
    if llaves.empty or llaves.isna().any().any():
        raise ValueError("Cohorte vacía o con identificadores nulos")
    if llaves.duplicated().any():
        raise ValueError("Cohorte con llaves duplicadas")

    pares = [
        [str(partition), str(key_value)]
        for partition, key_value in llaves.itertuples(index=False, name=None)
    ]
    pares.sort()
    contenido = json.dumps(pares, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(contenido.encode("utf-8")).hexdigest()

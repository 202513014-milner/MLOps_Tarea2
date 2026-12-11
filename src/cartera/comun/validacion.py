"""Reglas básicas de calidad para las particiones de la cartera.

Se basa en el diccionario extendido: ``key_value`` + ``partition`` identifica
un registro dentro del mes; ``p_fecinformacion`` es una fecha YYYYMMDD del
primer día del mes; ``target`` es binario. Los nulos de predictores se permiten
porque el diccionario registra variables con nulos y el pipeline los trata.
"""
from __future__ import annotations

import re

import pandas as pd

LLAVES_PARTICION = ("key_value", "partition")
PATRON_MES = re.compile(r"^p([1-9][0-9]*)$")


def _validar_llaves(df: pd.DataFrame, nombre: str) -> None:
    faltan = [c for c in LLAVES_PARTICION if c not in df.columns]
    if faltan:
        raise ValueError(f"{nombre}: faltan columnas llave {faltan}")
    if df.empty:
        raise ValueError(f"{nombre}: no contiene registros")
    for columna in LLAVES_PARTICION:
        valores = df[columna].astype("string").str.strip()
        if valores.isna().any() or valores.eq("").any():
            raise ValueError(f"{nombre}: llave {columna} contiene nulos o vacíos")
    if df.duplicated(list(LLAVES_PARTICION)).any():
        raise ValueError(f"{nombre}: llave (key_value, partition) duplicada")


def validar_particion(
    df: pd.DataFrame,
    mes: str,
    *,
    familia: str = "extrac",
    exigir_target: bool = True,
) -> dict:
    """Valida llaves y reglas del diccionario para un CSV mensual.

    ``familia`` admite ``extrac``, ``data_extra`` o ``targets_extra``. El target
    de fuga puede ser nulo por el rezago de observación descrito en el diccionario.
    """
    match = PATRON_MES.fullmatch(str(mes))
    if not match:
        raise ValueError(f"Mes inválido: {mes!r}; se esperaba pN")
    if familia not in {"extrac", "data_extra", "targets_extra"}:
        raise ValueError(f"Familia de archivos no reconocida: {familia}")

    _validar_llaves(df, f"{mes}_{familia}")
    particiones = set(df["partition"].astype("string").str.strip())
    if particiones != {str(mes)}:
        raise ValueError(
            f"{mes}_{familia}: partition debe ser {mes}, se encontró {sorted(particiones)}"
        )

    if familia == "extrac":
        if "p_fecinformacion" not in df:
            raise ValueError(f"{mes}_extrac: falta p_fecinformacion")
        fechas = df["p_fecinformacion"].astype("string").str.replace(r"\.0$", "", regex=True)
        parsed = pd.to_datetime(fechas, format="%Y%m%d", errors="coerce")
        if parsed.isna().any():
            raise ValueError(f"{mes}_extrac: p_fecinformacion debe tener formato YYYYMMDD")
        if not parsed.dt.is_month_start.all() or parsed.dt.to_period("M").nunique() != 1:
            raise ValueError(
                f"{mes}_extrac: p_fecinformacion debe corresponder a un único mes y al día 1"
            )
        if exigir_target:
            if "target" not in df:
                raise ValueError(f"{mes}_extrac: falta target")
            if df["target"].isna().any():
                raise ValueError(f"{mes}_extrac: target contiene nulos")
            if not df["target"].isin([0, 1]).all():
                raise ValueError(f"{mes}_extrac: target debe ser binario (0/1)")

    if familia == "targets_extra" and "cancela_3m" in df:
        observados = df["cancela_3m"].dropna()
        if not observados.isin([0, 1]).all():
            raise ValueError(f"{mes}_targets_extra: cancela_3m debe ser binario cuando se observa")

    return {
        "mes": str(mes),
        "familia": familia,
        "filas": int(len(df)),
        "columnas": int(len(df.columns)),
        "llave_unica": True,
    }


def validar_cohorte_exacta(base: pd.DataFrame, extra: pd.DataFrame, nombre: str) -> None:
    """Rechaza filas ausentes o sobrantes antes de unir archivos del mismo mes."""
    _validar_llaves(base, "base")
    _validar_llaves(extra, nombre)
    llaves_base = pd.MultiIndex.from_frame(base[list(LLAVES_PARTICION)].astype("string"))
    llaves_extra = pd.MultiIndex.from_frame(extra[list(LLAVES_PARTICION)].astype("string"))
    faltan = llaves_base.difference(llaves_extra)
    sobran = llaves_extra.difference(llaves_base)
    if len(faltan) or len(sobran):
        raise ValueError(
            f"{nombre}: cohorte distinta; faltan {len(faltan)} llaves y sobran {len(sobran)}"
        )


def validar_meses_consecutivos(meses: list[str]) -> None:
    """Verifica formato, orden y ausencia de huecos en la secuencia pN."""
    if not meses:
        raise ValueError("No se definieron meses")
    numeros = []
    for mes in meses:
        match = PATRON_MES.fullmatch(str(mes))
        if not match:
            raise ValueError(f"Mes inválido: {mes!r}; se esperaba pN")
        numeros.append(int(match.group(1)))
    if numeros != sorted(set(numeros)):
        raise ValueError("Los meses deben estar ordenados y no repetirse")
    if any(actual != previo + 1 for previo, actual in zip(numeros, numeros[1:])):
        raise ValueError("Hay meses faltantes en la secuencia")


def validar_esquema_compatible(particiones: dict[str, pd.DataFrame]) -> None:
    """Exige que los CSV de una misma familia mensual compartan columnas."""
    if not particiones:
        raise ValueError("No se entregaron particiones para comparar")
    referencia_mes = next(iter(particiones))
    referencia = set(particiones[referencia_mes].columns)
    for mes, df in particiones.items():
        columnas = set(df.columns)
        if columnas != referencia:
            raise ValueError(
                f"{mes}: esquema distinto a {referencia_mes}; "
                f"faltan {sorted(referencia - columnas)}; "
                f"sobran {sorted(columnas - referencia)}"
            )

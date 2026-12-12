"""Unión de pN_extrac + pN_data_extra + pN_targets_extra por key_value + partition."""
import re
import warnings
from pathlib import Path

import pandas as pd

from src.cartera.comun.validacion import (
    validar_cohorte_exacta,
    validar_esquema_compatible,
    validar_meses_consecutivos,
    validar_particion,
)

LLAVES = ["key_value", "partition"]


def meses_disponibles(input_dir):
    """Meses con archivo base, en orden numérico (sirve para p13, p14...)."""
    nums = [int(m.group(1)) for f in Path(input_dir).glob("p*_extrac.csv")
            if (m := re.fullmatch(r"p(\d+)_extrac\.csv", f.name))]
    meses = [f"p{n}" for n in sorted(nums)]
    validar_meses_consecutivos(meses)
    _validar_esquemas_mensuales(Path(input_dir), meses)
    return meses


def validar_serie_mensual(input_dir, meses):
    """Valida continuidad y presencia de los meses solicitados en una entrada."""
    solicitados = [str(m) if str(m).startswith("p") else f"p{m}" for m in meses]
    validar_meses_consecutivos(solicitados)
    disponibles = set(meses_disponibles(input_dir))
    faltantes = sorted(set(solicitados) - disponibles)
    if faltantes:
        raise FileNotFoundError(f"Faltan meses solicitados: {faltantes}")
    return solicitados


def _validar_esquemas_mensuales(root, meses):
    """Compara encabezados por familia sin cargar el contenido de los CSV."""
    for familia in ("extrac", "data_extra", "targets_extra"):
        particiones = {}
        for mes in meses:
            ruta = root / f"{mes}_{familia}.csv"
            if ruta.is_file():
                particiones[mes] = pd.read_csv(ruta, nrows=0)
        if len(particiones) > 1:
            validar_esquema_compatible(particiones)


def _unir(base, ruta, nombre, mes, familia):
    extra = pd.read_csv(ruta)
    validar_particion(extra, mes, familia=familia)
    repetidas = [c for c in extra if c in base and c not in LLAVES]
    if repetidas:
        raise ValueError(f"{nombre}: columnas que ya están en la base: {repetidas}")
    # El contrato del diccionario exige igualdad exacta de cohortes en cada
    # archivo extra. Una unión left detecta faltantes de extra, pero descartaría
    # silenciosamente filas que solo existan en extra.
    validar_cohorte_exacta(base, extra, nombre)
    out = base.merge(extra, on=LLAVES, how="left", validate="one_to_one", indicator=True)
    sin_par = int((out.pop("_merge") != "both").sum())
    if sin_par:
        raise ValueError(f"{nombre}: {sin_par} clientes de la base sin fila")
    return out


def cargar_particion(input_dir, mes, con_targets=True, con_extra=True):
    """mes: 7 o "p7". Con con_targets=False (inferencia) no queda ningún target ni dato futuro."""
    mes = f"p{mes}" if isinstance(mes, int) else mes
    root = Path(input_dir)
    df = pd.read_csv(root / f"{mes}_extrac.csv")
    # Validar antes de quitar targets: los CSV de inferencia pueden no tenerlo.
    validar_particion(df, mes, familia="extrac", exigir_target=con_targets)
    if not con_targets:
        df = df.drop(columns=["target", "target_venta_1"], errors="ignore")
    for activo, sufijo in ((con_extra, "data_extra"), (con_targets, "targets_extra")):
        if not activo:
            continue
        ruta = root / f"{mes}_{sufijo}.csv"
        if ruta.is_file():
            df = _unir(df, ruta, ruta.name, mes, sufijo)
        else:
            warnings.warn(f"Falta {ruta.name}: se continúa sin esas columnas")
    return df


def columnas_features(df, cfg, columnas_targets_extra=()):
    """Predictores válidos: sin identificadores, fechas, targets, datos futuros ni duplicadas."""
    fuera = set(cfg["cartera"]["no_features"])
    fuera |= set(cfg["cartera_entrenamiento"]["duplicadas_descartar"])
    fuera |= set(columnas_targets_extra) | set(COLUMNAS_FUTURAS)
    return [c for c in df.columns if c not in fuera]


COLUMNAS_FUTURAS = [
    "monto_aceptado", "copamiento", "plazo_meses", "cuota_mensual", "excede_cem", "meses_observados",
    "meses_vigencia", "cancelado_anticipado", "censurado", "saldo_mes_1", "cancela_3m",
]


def filas_entrenamiento(df, modelo):
    """Filas que usa cada modelo: propension (todas), monto (compradores), fuga (compradores con target)."""
    if modelo == "propension":
        return df
    compradores = df[df["target"] == 1]
    return compradores if modelo == "monto" else compradores.dropna(subset=["cancela_3m"])


if __name__ == "__main__":
    import sys

    carpeta = sys.argv[1]
    for mes in meses_disponibles(carpeta):
        d = cargar_particion(carpeta, mes)
        compras = int(d["target"].sum()) if "target" in d else "-"
        fuga = int(d["cancela_3m"].notna().sum()) if "cancela_3m" in d else "-"
        print(f"{mes}: filas={len(d)} columnas={d.shape[1]} compras={compras} con_cancela_3m={fuga}")

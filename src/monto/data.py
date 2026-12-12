"""Carga particiones y construye la cohorte para regresión de monto aceptado."""
from pathlib import Path
import pandas as pd
import numpy as np
from src.cartera.comun.datos import validar_serie_mensual

KEYS = ["key_value", "partition"]
TARGET_BUY = "target"
TARGET_AMOUNT = "monto_aceptado"
FUTURE_TARGETS = {
    "target", "target_venta_1", "monto_aceptado", "copamiento", "plazo_meses",
    "cuota_mensual", "excede_cem", "meses_observados", "meses_vigencia",
    "cancelado_anticipado", "censurado", "saldo_mes_1", "cancela_3m",
}
METADATA = {"key_value", "codunicocli", "tip_doc", "partition", "p_fecinformacion", "fch_creacion", "_periodo"}


def cargar_particion(input_dir, p, config):
    root = Path(input_dir)
    base = pd.read_csv(root / f"p{p}_extrac.csv", low_memory=False)
    extra = pd.read_csv(root / f"p{p}_data_extra.csv", low_memory=False)
    targets = pd.read_csv(root / f"p{p}_targets_extra.csv", low_memory=False)
    if not base["key_value"].is_unique:
        raise ValueError(f"p{p}: key_value duplicado en base")
    df = base.merge(extra, on=KEYS, how="left", validate="one_to_one")
    df = df.merge(targets, on=KEYS, how="left", validate="one_to_one")
    if len(df) != len(base):
        raise ValueError(f"p{p}: el merge modificó el número de filas")
    return df


def preparar_cohorte(df, month, target_buy=TARGET_BUY, target_amount=TARGET_AMOUNT):
    """Conserva compradores con monto observado positivo; nunca imputa el target."""
    buy = pd.to_numeric(df[target_buy], errors="coerce")
    amount = pd.to_numeric(df[target_amount], errors="coerce")
    mask = buy.eq(1) & amount.notna() & np.isfinite(amount) & amount.gt(0)
    out = df.loc[mask].copy()
    out[target_amount] = amount.loc[mask].astype(float)
    out["_periodo"] = int(month)
    return out


def seleccionar_features(df, config):
    forbidden = FUTURE_TARGETS | METADATA | set(config.get("drop_features", []))
    offer_col=config.get("offer_column", "monto")
    if offer_col not in df.columns:
        raise ValueError(f"Falta columna de oferta disponible en scoring: {offer_col}")
    features = [c for c in df.columns if c not in forbidden]
    if not features:
        raise ValueError("La selección dejó cero predictores")
    return features


def cargar_cohortes(input_dir, months, config):
    cohorts = {}
    for p in months:
        df = cargar_particion(input_dir, p, config)
        cohorts[p] = preparar_cohorte(df, p, config.get("target_buy", TARGET_BUY), config.get("target_amount", TARGET_AMOUNT))
    return cohorts

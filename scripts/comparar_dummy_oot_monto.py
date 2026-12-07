from pathlib import Path
import sys

import pandas as pd
import yaml
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.monto.data import cargar_cohortes
from src.monto.evaluation import metricas_monto


config_path = ROOT / "config" / "monto.yaml"
with config_path.open(encoding="utf-8") as f:
    config = yaml.safe_load(f)

input_dir = (ROOT / config["input_dir"]).resolve()
output_dir = (ROOT / config["output_dir"]).resolve()

train_months = config["train_months"]
oot_months = config["oot_months"]
all_months = sorted(set(train_months + oot_months))

cohorts = cargar_cohortes(input_dir, all_months, config)
train = pd.concat([cohorts[m] for m in train_months], ignore_index=True)

target_col = config["target_amount"]
offer_col = config["offer_column"]

# DummyRegressor ignora los predictores; se ajusta solo con los montos
# válidos de la misma cohorte de entrenamiento P1–P6.
dummy = DummyRegressor(strategy="median")
dummy.fit(train[[offer_col]], train[target_col])

dummy_rows = []
for month in oot_months:
    df = cohorts[month]
    metrics = metricas_monto(
        df[target_col],
        dummy.predict(df[[offer_col]]),
        df[offer_col],
    )
    dummy_rows.append({
        "month": f"p{month}",
        "n_buyers_dummy": len(df),
        "mae_dummy_soles": metrics["mae_soles"],
        "rmse_dummy_soles": metrics["rmse_soles"],
    })

dummy_oot = pd.DataFrame(dummy_rows)
rf_oot = pd.read_csv(output_dir / "backtesting_p7_p12.csv")

result = rf_oot.merge(dummy_oot, on="month", validate="one_to_one")

if not (result["n_buyers"] == result["n_buyers_dummy"]).all():
    raise ValueError("La cantidad de compradores del RF y del Dummy no coincide.")

result["mae_relativo_dummy_pct"] = (
    result["mae_soles"] / result["mae_dummy_soles"] * 100
)

result["monto_promedio_real_soles"] = (
    result["monto_real_total_soles"] / result["n_buyers"]
)
result["mae_normalizado_rf_pct"] = (
    result["mae_soles"] / result["monto_promedio_real_soles"] * 100
)
result["mae_normalizado_dummy_pct"] = (
    result["mae_dummy_soles"] / result["monto_promedio_real_soles"] * 100
)

evidence_dir = ROOT / "docs" / "evidencias" / "monto_adquisicion"
evidence_dir.mkdir(parents=True, exist_ok=True)
evidence_path = evidence_dir / "comparacion_mae_rf_dummy_oot.csv"
result.to_csv(evidence_path, index=False)

mae_rf_promedio = result["mae_soles"].mean()
mae_dummy_promedio = result["mae_dummy_soles"].mean()
mae_relativo_promedio = mae_rf_promedio / mae_dummy_promedio * 100

print(result[[
    "month",
    "n_buyers",
    "mae_soles",
    "mae_dummy_soles",
    "mae_relativo_dummy_pct",
    "mae_normalizado_rf_pct",
    "mae_normalizado_dummy_pct",
]].round(2).to_string(index=False))

print(f"\nMAE RF promedio P7–P12: S/ {mae_rf_promedio:,.2f}")
print(f"MAE Dummy promedio P7–P12: S/ {mae_dummy_promedio:,.2f}")
print(f"MAE relativo al Dummy P7–P12: {mae_relativo_promedio:.2f}%")
print(f"Evidencia guardada en: {evidence_path}")
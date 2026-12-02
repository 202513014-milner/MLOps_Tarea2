import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import joblib
import pandas as pd
import yaml

from src.monto.data import cargar_cohortes
from src.monto.tracking import registrar_modelo

with (ROOT / "config" / "monto.yaml").open(encoding="utf-8") as f:
    config = yaml.safe_load(f)

salida = ROOT / config["output_dir"]
modelo = joblib.load(salida / "monto_adquisicion_champion.joblib")
metadata_path = salida / "monto_adquisicion_metadata.json"
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

# Reconstruye una muestra de entrada para la firma de MLflow.
# No ajusta ni vuelve a entrenar el modelo.
cohortes = cargar_cohortes(
    config["input_dir"],
    metadata["train_months"],
    config,
)
train = pd.concat(
    [cohortes[m] for m in metadata["train_months"]],
    ignore_index=True,
)
faltantes = [c for c in metadata["features"] if c not in train.columns]
if faltantes:
    raise ValueError(f"Faltan columnas para la muestra de MLflow: {faltantes}")

X_example = train[metadata["features"]].head(20)
if X_example.empty:
    raise ValueError("No se pudo construir la muestra de entrada.")

tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
if not tracking_uri:
    raise RuntimeError(
        "Define la variable MLFLOW_TRACKING_URI antes de registrar."
    )

config.setdefault("mlflow", {}).update({
    "enabled": True,
    "tracking_uri": tracking_uri,
    "experiment": "automl-venta-financiera-monto-adquisicion",
    "registered_model_name": "automl-venta-financiera-monto-adquisicion",
    "alias": "champion",
    "promote_champion": True,
})

resultado = registrar_modelo(
    modelo,
    metadata,
    config,
    {
        "X_example": X_example,
        "data_hash": metadata["data_hash"],
        "files": [
            salida / "hpo_results.json",
            salida / "backtesting_p7_p12.csv",
            metadata_path,
        ],
    },
)

print("Registro MLflow:", resultado)
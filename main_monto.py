"""Ejecuta el pipeline de entrenamiento del modelo de monto."""
import argparse
from pathlib import Path
import yaml
from src.monto.training import entrenar


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="config/monto.yaml")
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result=entrenar(cfg)
    print("Modelo campeón de monto:",result["metadata"]["model_name"])
    print("MAE temporal capado (S/):",round(result["metadata"]["validation_mae_soles"],2))
    print("Backtesting p7-p12:")
    print(result["backtesting"].to_string(index=False))
    if result["tracking"]: print("MLflow:",result["tracking"])

if __name__=="__main__": main()

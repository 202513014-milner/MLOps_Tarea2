"""Persistencia local de modelo, parámetros, corte y huella de datos."""
import json
from pathlib import Path
import joblib


def guardar_modelo(model, metadata, output_dir):
    root=Path(output_dir); root.mkdir(parents=True,exist_ok=True)
    model_path=root/"monto_adquisicion_champion.joblib"
    meta_path=root/"monto_adquisicion_metadata.json"
    joblib.dump(model,model_path)
    meta_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    return {"model_path":str(model_path),"metadata_path":str(meta_path)}


def cargar_modelo(path):
    return joblib.load(path)

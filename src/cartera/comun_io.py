"""Utilidades de inferencia y monitoreo: config, modelos, rutas y JSON."""
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

from src.cartera.comun import contratos, simulados

ROOT = Path(__file__).resolve().parents[2]
TIPOS = {"propension": "clasificacion", "monto": "regresion", "fuga": "clasificacion"}


def cargar_config(path="config/config.yaml"):
    cfg = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    for clave, env in (("input_dir", "DATA_INPUT_DIR"), ("output_dir", "DATA_OUTPUT_DIR")):
        valor = Path(os.environ.get(env) or cfg[clave])
        cfg[clave] = str(valor if valor.is_absolute() else (ROOT / valor).resolve())
    return cfg


def es_simulado(cfg):
    return bool(cfg["cartera_inferencia"]["usar_simulados"])


def dir_salida(cfg):
    """Lo simulado va a una carpeta aparte: nunca se mezcla con resultados reales."""
    base = Path(cfg["output_dir"])
    return (base / "simulado" if es_simulado(cfg) else base) / cfg["cartera"]["salida_subdir"]


def dir_reportes(cfg):
    if es_simulado(cfg):
        return Path(cfg["output_dir"]) / "simulado" / "reports"
    ruta = Path(cfg["cartera"]["reportes_dir"])
    return ruta if ruta.is_absolute() else ROOT / ruta


def dir_monitoreo(cfg):
    """Donde van los monitoreo_pN.json; es la carpeta que lee el tablero."""
    return dir_reportes(cfg) / "data"


def _mlflow(cfg):
    import mlflow

    from src.tracking import tracking_uri
    mlflow.set_tracking_uri(tracking_uri(cfg))
    return mlflow


def completar_columnas(modelo):
    """El envoltorio de monto se crea ya entrenado y no copia feature_names_in_ de su pipeline."""
    interno = getattr(modelo, "estimator", None)
    if not hasattr(modelo, "feature_names_in_") and hasattr(interno, "feature_names_in_"):
        modelo.feature_names_in_ = interno.feature_names_in_
    return modelo


def cargar_modelos(cfg):
    """{nombre: (modelo, info)} para los tres modelos de la cartera (contrato C1)."""
    out = {}
    for i, (nombre, m) in enumerate(cfg["cartera"]["modelos"].items()):
        if es_simulado(cfg):
            modelo = simulados.ModeloSimulado(TIPOS[nombre], seed=i)
            info = {"version": "simulado", "run_id": ""}
        else:
            mlflow = _mlflow(cfg)
            import mlflow.sklearn
            v = mlflow.MlflowClient().get_model_version_by_alias(m["registry_name"], m["alias"])
            modelo = mlflow.sklearn.load_model(f"models:/{m['registry_name']}/{v.version}")
            info = {"version": str(v.version), "run_id": v.run_id}
        completar_columnas(modelo)
        pi = cfg["cartera_inferencia"].get("prevalencia_real", {}).get(nombre)
        if pi and not es_simulado(cfg):
            modelo.prevalencia_real_ = float(pi)
        contratos.validar_modelo(modelo)
        out[nombre] = (modelo, info)
    return out


def predecir(modelo, nombre, df):
    """Probabilidad (clasificación) o soles (regresión). No hace fit."""
    cols = list(modelo.feature_names_in_)
    faltan = [c for c in cols if c not in df]
    if faltan:
        raise ValueError(f"Modelo {nombre}: faltan columnas {faltan[:10]} (¿falta pN_data_extra.csv?)")
    if TIPOS[nombre] == "regresion":
        return modelo.predict(df[cols])
    p = modelo.predict_proba(df[cols])[:, 1]
    pi = getattr(modelo, "prevalencia_real_", None)
    return p if pi is None else corregir_balanceo(p, pi)


def corregir_balanceo(p, prevalencia):
    """Deshace las clases balanceadas del entrenamiento (D17). No cambia el orden de p."""
    p = np.asarray(p, float)
    real = p * prevalencia
    return real / (real + (1 - p) * (1 - prevalencia))


def ram_max_mb():
    """Memoria máxima del proceso; None donde no existe `resource` (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def limpio(x):
    """Convierte NaN/inf y tipos de numpy a algo válido en JSON."""
    if isinstance(x, dict):
        return {str(k): limpio(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [limpio(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def guardar_json(ruta, datos):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(limpio(datos), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def registrar(cfg, sufijo, nombre, tags, metricas, archivos):
    """Run en MLflow enlazado a los runs de entrenamiento. No registra corridas simuladas."""
    if es_simulado(cfg):
        return None
    mlflow = _mlflow(cfg)
    mlflow.set_experiment(f"{cfg['mlflow']['experiment']}-cartera-{sufijo}")
    with mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags(tags)
        mlflow.log_metrics({k: float(v) for k, v in metricas.items() if v is not None and v == v})
        for f in archivos:
            mlflow.log_artifact(str(f))
        return run.info.run_id

"""Registro MLflow separado para el modelo de monto; nunca toca propensión."""
import hashlib
import os
from pathlib import Path


def huella_datos(input_dir, months):
    h=hashlib.sha256()
    root=Path(input_dir)
    for p in sorted(months):
        for suffix in ("extrac", "data_extra", "targets_extra"):
            f=root/f"p{p}_{suffix}.csv"
            if f.exists():
                h.update(f"{f.name}:".encode())
                with f.open("rb") as stream:
                    for block in iter(lambda:stream.read(1024*1024), b""):
                        h.update(block)
    return h.hexdigest()


def registrar_modelo(model, metadata, config, artifacts):
    """Registra el campeón de monto y su procedencia, separado de propensión."""
    settings=config.get("mlflow", {})
    if not settings.get("enabled", False):
        return None
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient
    from src.provenance import tags_trazabilidad

    # En Docker prevalece el endpoint de servicio configurado por Compose.
    uri=os.environ.get("MLFLOW_TRACKING_URI") or settings.get("tracking_uri")
    if not uri:
        raise ValueError("Define MLFLOW_TRACKING_URI o mlflow.tracking_uri para registrar el modelo")
    mlflow.set_tracking_uri(uri)
    experiment=settings.get("experiment", "automl-venta-financiera-monto-adquisicion")
    mlflow.set_experiment(experiment)
    model_name=settings.get("registered_model_name", "automl-venta-financiera-monto-adquisicion")
    client=MlflowClient()
    example=artifacts["X_example"]
    signature=infer_signature(example, model.predict(example))
    airflow_run_id=os.environ.get("AIRFLOW_CTX_DAG_RUN_ID", "local")
    tags=tags_trazabilidad(
        config,
        data_hash=artifacts["data_hash"],
        run_key=airflow_run_id,
        extra={
            "modelo_familia":"monto_adquisicion",
            "target":metadata["target"],
            "train_months":",".join(map(str,metadata["train_months"])),
            "selection_metric":"mae_temporal_soles",
            "champion_scope":"monto_only",
            "registered_model_name":model_name,
        },
    )
    with mlflow.start_run(run_name=f"monto_{metadata['model_name']}") as run:
        mlflow.set_tags({k:str(v) for k,v in tags.items()})
        mlflow.log_params({"estimator":metadata["model_name"], "cohort":"target==1; amount>0",
            "feature_count":len(metadata["features"]), "train_months":str(metadata["train_months"])})
        mlflow.log_metrics({"validation.mae_soles":metadata["validation_mae_soles"],
            "validation.rmse_soles":metadata["validation_rmse_soles"],
            "validation.abs_total_error_soles":metadata["validation_abs_total_error_soles"]})
        for f in artifacts["files"]: mlflow.log_artifact(str(f))
        mlflow.sklearn.log_model(model,
            name="monto_model",
            signature=signature,
            input_example=example,
            serialization_format="cloudpickle",
        )
        version=mlflow.register_model(f"runs:/{run.info.run_id}/monto_model", model_name)
        for key in ("target", "data_hash", "git_commit", "docker_image", "airflow_dag_run_id"):
            value=tags.get(key)
            if value:
                client.set_model_version_tag(model_name, version.version, key, str(value))
        if settings.get("promote_champion", False):
            client.set_registered_model_alias(model_name, settings.get("alias", "champion"), version.version)
        return {"run_id":run.info.run_id, "registered_model":model_name, "version":version.version,
                "alias_promoted":bool(settings.get("promote_champion",False)),
                "airflow_dag_run_id":tags.get("airflow_dag_run_id"),
                "git_commit":tags.get("git_commit"),
                "docker_image":tags.get("docker_image")}

"""Registro MLflow separado para el modelo de monto; nunca toca propensión."""
import hashlib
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
    """Log/register si está habilitado; el alias se mueve solo con opt-in explícito."""
    settings=config.get("mlflow", {})
    if not settings.get("enabled", False):
        return None
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient
    uri=settings.get("tracking_uri")
    if not uri:
        raise ValueError("mlflow.tracking_uri debe apuntar explícitamente al servidor esperado")
    mlflow.set_tracking_uri(uri)
    experiment=settings.get("experiment", "automl-venta-financiera-monto-adquisicion")
    mlflow.set_experiment(experiment)
    model_name=settings.get("registered_model_name", "automl-venta-financiera-monto-adquisicion")
    client=MlflowClient()
    example=artifacts["X_example"]
    signature=infer_signature(example, model.predict(example))
    with mlflow.start_run(run_name=f"monto_{metadata['model_name']}") as run:
        mlflow.set_tags({"modelo_familia":"monto_adquisicion", "target":metadata["target"],
            "train_months":",".join(map(str,metadata["train_months"])), "data_hash":artifacts["data_hash"],
            "selection_metric":"mae_temporal_soles", "champion_scope":"monto_only"})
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
    serialization_format="cloudpickle",)
        version=mlflow.register_model(f"runs:/{run.info.run_id}/monto_model", model_name)
        client.set_model_version_tag(model_name, version.version, "target", metadata["target"])
        client.set_model_version_tag(model_name, version.version, "data_hash", artifacts["data_hash"])
        if settings.get("promote_champion", False):
            client.set_registered_model_alias(model_name, settings.get("alias", "champion"), version.version)
        return {"run_id":run.info.run_id, "registered_model":model_name, "version":version.version,
                "alias_promoted":bool(settings.get("promote_champion",False))}

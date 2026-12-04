"""Copia el champion de propensión (modelo 1) desde el MLflow de la P3 al actual, sin reentrenar.

Uso (dentro del contenedor): python scripts/importar_champion_propension.py http://mlflow-p3:5000
"""
import sys

import mlflow
import mlflow.sklearn

NOMBRE, ALIAS = "automl-venta-financiera", "champion"
origen, destino = sys.argv[1], mlflow.get_tracking_uri()

mlflow.set_tracking_uri(origen)
cliente = mlflow.MlflowClient(origen)
version = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
run = cliente.get_run(version.run_id)
modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}/{version.version}")
print("Origen: versión", version.version, "run", version.run_id, "auc", run.data.metrics.get("auc"))

mlflow.set_tracking_uri(destino)
try:
    actual = mlflow.MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
    sys.exit(f"Ya existe {NOMBRE}@{ALIAS} (versión {actual.version}): no se cambia nada.")
except mlflow.exceptions.MlflowException:
    pass

mlflow.set_experiment("automl-venta-financiera")
with mlflow.start_run(run_name="importado_champion_propension") as nuevo:
    mlflow.set_tags({k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")})
    mlflow.set_tags({"importado_de_run_id": version.run_id, "importado_de_version": version.version,
                     "reentrenado": "no"})
    mlflow.log_params(run.data.params)
    mlflow.log_metrics(run.data.metrics)
    info = mlflow.sklearn.log_model(modelo, artifact_path="model", serialization_format="cloudpickle")
    nueva = mlflow.register_model(info.model_uri, NOMBRE).version
    mlflow.MlflowClient().set_registered_model_alias(NOMBRE, ALIAS, nueva)
print(f"Listo: {NOMBRE}@{ALIAS} versión {nueva}, run {nuevo.info.run_id}")

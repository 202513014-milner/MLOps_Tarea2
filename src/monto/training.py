"""Entrena, selecciona y persiste el campeón independiente de monto."""
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from src.monto.preprocessing import crear_preprocesador
from src.monto.hpo import ejecutar_hpo, candidatos
from src.monto.backtesting import backtesting_oot


def entrenar(config):
    input_dir=Path(config["input_dir"]); output_dir=Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    months=sorted(set(config["train_months"] + config["oot_months"]))
    from src.monto.data import cargar_cohortes, seleccionar_features
    from src.monto.evaluation import GetBestModel
    cohorts=cargar_cohortes(input_dir, months, config)
    train_all=pd.concat([cohorts[m] for m in config["train_months"]], ignore_index=True)
    features=seleccionar_features(train_all, config)
    if train_all.empty: raise ValueError("No hay compradores válidos en p1-p6")
    rows, _=ejecutar_hpo(cohorts, features, config)
    if not rows: raise RuntimeError("HPO sin resultados; revisa cohortes, targets y folds")
    best=GetBestModel(rows, config)
    model_map=candidatos(config, config.get("random_seed",42))
    X=train_all[features]; y=train_all[config["target_amount"]]
    model=Pipeline([("preprocessing", crear_preprocesador(X, config)), ("model", clone(model_map[best["model_name"]]))])
    model.set_params(**best["params"]); model.fit(X,y)
    from src.monto.inference import MontoLimitadoRegressor
    model=MontoLimitadoRegressor(model, config["offer_column"])
    hpo_path=output_dir/"hpo_results.json"
    hpo_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    from src.monto.backtesting import backtesting_oot
    bt=backtesting_oot(model, cohorts, features, config)
    bt.to_csv(output_dir/"backtesting_p7_p12.csv", index=False)
    from src.monto.tracking import registrar_modelo, huella_datos
    data_hash=huella_datos(input_dir, months)
    buyers_over_offer=0; max_over_offer_pct=0.0
    offer=pd.to_numeric(train_all[config["offer_column"]],errors="coerce")
    y_actual=train_all[config["target_amount"]]
    valid_offer=offer.notna() & np.isfinite(offer) & offer.gt(0)
    over=valid_offer & y_actual.gt(offer)
    if over.any(): max_over_offer_pct=float(((y_actual[over]/offer[over]-1)*100).max())
    buyers_over_offer=int(over.sum())
    metadata={"model_name":best["model_name"], "params":best["params"], "target":config["target_amount"],
        "cohort":"target == 1 y monto_aceptado > 0", "train_months":config["train_months"],
        "oot_months":config["oot_months"], "features":features,
        "selection_metric":"MAE promedio por validación temporal p4-p6 (menor es mejor); desempate por error total",
        "validation_mae_soles":best["mae_mean_soles"], "validation_rmse_soles":best["rmse_mean_soles"],
        "validation_abs_total_error_soles":best["abs_total_error_mean_soles"], "data_hash":data_hash,
        "offer_column":config["offer_column"],
        "business_metric":"error absoluto entre suma estimada (capada a monto ofertado) y suma real, S/",
        "prediction_limit":"clip(pred, 0, monto ofertado), aplicado en HPO, backtesting e inferencia",
        "p1_p6_buyers_above_offer":buyers_over_offer,
        "p1_p6_pct_buyers_above_offer":float(buyers_over_offer/max(len(train_all),1)*100),
        "p1_p6_max_observed_over_offer_pct":max_over_offer_pct, 
        "oot_results":bt.to_dict(orient="records")}
    from src.monto.registry import guardar_modelo
    persisted=guardar_modelo(model,metadata,output_dir)
    metadata_path=Path(persisted["metadata_path"])
    tracking=registrar_modelo(model, metadata, config, {"X_example":X.head(min(20,len(X))),
        "data_hash":data_hash, "files":[hpo_path, output_dir/"backtesting_p7_p12.csv", metadata_path]})
    return {"model":model, "metadata":metadata, "hpo":rows, "backtesting":bt, "tracking":tracking}

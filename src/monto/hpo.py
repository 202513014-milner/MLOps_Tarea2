"""HPO temporal expansivo con MAE como criterio de regresión."""
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from src.monto.preprocessing import crear_preprocesador
from src.monto.evaluation import metricas_monto


def candidatos(config, seed=42):
    models = {
        "dummy_mediana": DummyRegressor(strategy="median"),
        "ridge": Ridge(),
        "random_forest": RandomForestRegressor(n_estimators=250, max_features=0.8, n_jobs=int(config.get("estimator_threads",1)), random_state=seed),
        "extra_trees": ExtraTreesRegressor(n_estimators=250, max_features=0.8, n_jobs=int(config.get("estimator_threads",1)), random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(loss="huber", random_state=seed),
    }
    if config.get("include_external_boosters", True):
        try:
            from catboost import CatBoostRegressor
            models["catboost"] = CatBoostRegressor(verbose=False, allow_writing_files=False, thread_count=int(config.get("estimator_threads",1)), random_seed=seed)
        except ImportError: pass
        try:
            from xgboost import XGBRegressor
            models["xgboost"] = XGBRegressor(objective="reg:squarederror", n_jobs=int(config.get("estimator_threads",1)), random_state=seed)
        except ImportError: pass
        try:
            from lightgbm import LGBMRegressor
            models["lightgbm"] = LGBMRegressor(objective="mae", n_jobs=int(config.get("estimator_threads",1)), verbosity=-1, random_state=seed)
        except ImportError: pass
    return models


def espacios(config):
    return {
        "dummy_mediana": [{}],
        "ridge": [{"model__alpha": a} for a in config.get("ridge_alpha", [1.0, 10.0, 50.0])],
        "random_forest": [{"model__min_samples_leaf": l, "model__max_features": f} for l in config.get("tree_leaf", [5, 20]) for f in config.get("max_features", [0.6, 1.0])],
        "extra_trees": [{"model__min_samples_leaf": l, "model__max_features": f} for l in config.get("tree_leaf", [5, 20]) for f in config.get("max_features", [0.6, 1.0])],
        "gradient_boosting": [{"model__n_estimators": n, "model__max_depth": d, "model__learning_rate": lr} for n in config.get("boost_estimators", [100, 200]) for d in config.get("boost_depth", [2, 3]) for lr in config.get("learning_rate", [0.05, 0.1])],
        "catboost": [{"model__iterations": n, "model__depth": d, "model__learning_rate": lr} for n in config.get("cat_iterations", [250, 500]) for d in config.get("cat_depth", [5, 7]) for lr in config.get("learning_rate", [0.05])],
        "xgboost": [{"model__n_estimators": n, "model__max_depth": d, "model__learning_rate": lr} for n in config.get("boost_estimators", [250, 500]) for d in config.get("xgb_depth", [4, 6]) for lr in config.get("learning_rate", [0.05])],
        "lightgbm": [{"model__n_estimators": n, "model__num_leaves": leaf, "model__learning_rate": lr} for n in config.get("boost_estimators", [250, 500]) for leaf in config.get("lgb_leaves", [15, 31]) for lr in config.get("learning_rate", [0.05])],
    }


def folds_temporales(train_months, min_train_months=3):
    ordered = sorted(train_months)
    return [(ordered[:i], ordered[i]) for i in range(min_train_months, len(ordered))]


def ejecutar_hpo(cohorts, features, config):
    months = config["train_months"]
    folds = folds_temporales(months, config.get("min_train_months", 3))
    models, grids = candidatos(config, config.get("random_seed", 42)), espacios(config)
    rows = []
    for name, estimator in models.items():
        for params in grids[name]:
            scores=[]
            for fit_months, val_month in folds:
                train = __import__("pandas").concat([cohorts[m] for m in fit_months], ignore_index=True)
                val = cohorts[val_month]
                if train.empty or val.empty: continue
                Xtr, ytr = train[features], train[config["target_amount"]]
                Xv, yv = val[features], val[config["target_amount"]]
                pipe=Pipeline([("preprocessing", crear_preprocesador(Xtr, config)), ("model", clone(estimator))])
                pipe.set_params(**params); pipe.fit(Xtr, ytr)
                scores.append(metricas_monto(yv, pipe.predict(Xv), val[config["offer_column"]]) | {"validation_month": val_month})
            if scores:
                rows.append({"model_name": name, "params": params, "folds": scores,
                    "mae_mean_soles": sum(x["mae_soles"] for x in scores)/len(scores),
                    "rmse_mean_soles": sum(x["rmse_soles"] for x in scores)/len(scores),
                    "abs_total_error_mean_soles": sum(x["error_abs_total_soles"] for x in scores)/len(scores)})
    rows.sort(key=lambda x: (x["mae_mean_soles"], x["abs_total_error_mean_soles"]))
    return rows, models

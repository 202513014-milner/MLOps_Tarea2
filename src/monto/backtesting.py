"""Evaluación OOT p7-p12 del modelo final ajustado en p1-p6."""
import pandas as pd
from src.monto.evaluation import metricas_monto


def backtesting_oot(model, cohorts, features, config):
    rows=[]
    for month in config["oot_months"]:
        if month not in cohorts or cohorts[month].empty: continue
        df=cohorts[month]
        metrics=metricas_monto(df[config["target_amount"]], model.predict(df[features]), df[config["offer_column"]])
        rows.append({"month":f"p{month}", "n_buyers":len(df), **metrics})
    return pd.DataFrame(rows)

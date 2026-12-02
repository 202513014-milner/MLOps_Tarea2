"""Wrapper de inferencia que garantiza predicción dentro del rango [0, monto]."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from src.monto.evaluation import limitar_prediccion


class MontoLimitadoRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimator, offer_column="monto"):
        self.estimator=estimator
        self.offer_column=offer_column

    def fit(self, X, y):
        if self.offer_column not in X.columns:
            raise ValueError(f"No está la oferta requerida: {self.offer_column}")
        self.estimator.fit(X,y)
        self.feature_names_in_=np.asarray(X.columns,dtype=object)
        return self

    def predict(self, X):
        if self.offer_column not in X.columns:
            raise ValueError(f"No está la oferta requerida: {self.offer_column}")
        raw=self.estimator.predict(X)
        return limitar_prediccion(raw,pd.to_numeric(X[self.offer_column],errors="coerce").fillna(0).to_numpy())

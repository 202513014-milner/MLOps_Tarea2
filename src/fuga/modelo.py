"""Campeón de fuga calibrado. Cumple el contrato de inferencia: feature_names_in_ y predict_proba."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


def puntaje(pipeline, X):
    """Puntaje en escala logit; Ridge no tiene predict_proba y usa decision_function."""
    if hasattr(pipeline, "predict_proba"):
        p = np.clip(pipeline.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return np.asarray(pipeline.decision_function(X), dtype=float)


def ajustar_calibrador(puntajes, y):
    """Calibración sigmoide (Platt) sobre predicciones fuera de tiempo."""
    cal = LogisticRegression(C=1e6, max_iter=2000).fit(np.asarray(puntajes).reshape(-1, 1), y)
    if cal.coef_[0, 0] <= 0:
        raise ValueError("El calibrador invertiría el orden: revisar el modelo antes de registrarlo")
    return cal


class ModeloFugaCalibrado(ClassifierMixin, BaseEstimator):
    def __init__(self, pipeline=None, calibrador=None, columnas=None):
        self.pipeline = pipeline
        self.calibrador = calibrador
        self.columnas = columnas
        if columnas is not None:
            self.classes_ = np.array([0, 1])
            self.feature_names_in_ = np.array(columnas, dtype=object)

    def predict_proba(self, X):
        z = puntaje(self.pipeline, X[list(self.feature_names_in_)])
        return self.calibrador.predict_proba(z.reshape(-1, 1))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

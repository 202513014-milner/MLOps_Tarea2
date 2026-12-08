"""Preprocesamiento aprendido dentro del Pipeline para evitar fuga entre cortes."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer


def _categorias_texto(X):
    frame = pd.DataFrame(X).copy()
    for c in frame:
        frame[c] = frame[c].map(lambda v: str(v) if pd.notna(v) else None)
    return frame


def crear_preprocesador(X, config):
    declared = set(config.get("categorical_features", []))
    categorical = [c for c in X.columns if c in declared or not pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in X.columns if c not in categorical]
    transformers = []
    if numeric:
        steps = [("imputer", SimpleImputer(strategy="constant", fill_value=config.get("numeric_fill", -9999999), keep_empty_features=True))]
        if config.get("scale_numeric", True):
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    if categorical:
        try:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:  # compatibilidad con scikit-learn anterior
            encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", Pipeline([
            ("text", FunctionTransformer(_categorias_texto, validate=False)),
            ("imputer", SimpleImputer(strategy="constant", fill_value="SV", keep_empty_features=True)),
            ("ohe", encoder),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)

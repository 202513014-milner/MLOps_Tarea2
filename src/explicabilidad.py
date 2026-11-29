"""Explicabilidad con SHAP para priorizar las alertas de drift (usa el TreeSHAP nativo de CatBoost).

No entrena ni modifica el campeon. Es informativo: no cambia el semaforo.
"""
import numpy as np
import pandas as pd


def _columnas_salida(preprocesador):
    """Variable original de cada columna transformada, en el orden de salida del ColumnTransformer."""
    origen = []
    for nombre, transformador, columnas in preprocesador.transformers_:
        columnas = list(columnas)
        if nombre == "remainder" or not columnas:
            continue
        ohe = getattr(transformador, "named_steps", {}).get("ohe")
        if ohe is None:
            origen += columnas
        else:
            for columna, categorias in zip(columnas, ohe.categories_):
                origen += [columna] * len(categorias)
    return origen


def importancia_shap(champion, X, tamano=5000, semilla=42):
    """Media de |SHAP| (log-odds) por variable original sobre una muestra de X.

    Devuelve None si el estimador no es CatBoost. Las dummies de una misma variable se suman por cliente.
    """
    modelo = champion.named_steps["model"]
    if not hasattr(modelo, "get_feature_importance"):
        return None
    from catboost import Pool

    muestra = X.sample(n=min(int(tamano), len(X)), random_state=semilla)
    preprocesador = champion.named_steps["preprocessing"]
    matriz = preprocesador.transform(muestra)
    matriz = matriz.toarray() if hasattr(matriz, "toarray") else np.asarray(matriz)
    valores = modelo.get_feature_importance(Pool(matriz), type="ShapValues")[:, :-1]  # la ultima es el valor base
    origen = _columnas_salida(preprocesador)
    if len(origen) != valores.shape[1]:
        raise ValueError(f"SHAP: {valores.shape[1]} columnas transformadas y {len(origen)} nombres de origen.")
    por_variable = pd.DataFrame(valores, columns=origen).T.groupby(level=0).sum().T
    return {k: float(v) for k, v in por_variable.abs().mean().items()}


def resumen_shap(ref, mes, variables, top=10):
    """Cruza la importancia SHAP (referencia y mes) con el nivel de drift de cada variable."""
    if ref is None or mes is None:
        return {"disponible": False, "motivo": "el estimador no es CatBoost"}
    orden = sorted(ref, key=ref.get, reverse=True)
    detalle = {c: {"shap_referencia": ref[c], "shap_mes": mes[c], "ranking_referencia": i + 1,
                   "psi": variables[c]["psi"], "nivel": variables[c]["nivel"]} for i, c in enumerate(orden)}
    # Peso = parte de la importancia total (|SHAP| en la referencia) que aporta cada variable; suman 1.
    total = sum(ref.values())
    for c, d in detalle.items():
        d["peso"] = ref[c] / total if total else 0.0
        d["psi_x_peso"] = d["peso"] * d["psi"]
    return {
        "disponible": True,
        "psi_ponderado": float(sum(d["psi_x_peso"] for d in detalle.values())),
        "ranking_ponderado": sorted(detalle, key=lambda c: detalle[c]["psi_x_peso"], reverse=True)[:top],
        "unidad": "media de |SHAP| en log-odds",
        "top_referencia": orden[:top],
        "alertas_prioritarias": [c for c in orden[:top] if detalle[c]["nivel"] != "estable"],
        "variables": detalle,
    }

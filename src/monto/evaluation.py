"""Métricas, límite conservador de oferta y selector de campeón de regresión."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def limitar_prediccion(pred, oferta):
    """Aplica la política: 0 <= monto estimado <= monto ofertado."""
    pred=np.asarray(pred,dtype=float)
    oferta=np.asarray(oferta,dtype=float)
    if pred.shape != oferta.shape:
        raise ValueError("Predicciones y oferta deben tener la misma longitud")
    if not np.isfinite(oferta).all() or (oferta < 0).any():
        raise ValueError("La oferta debe ser finita y no negativa para aplicar el límite")
    if not np.isfinite(pred).all():
        raise ValueError("El modelo produjo predicciones no finitas")
    return np.minimum(np.maximum(pred,0.0),oferta)


def predecir_limitado(model, X, oferta):
    return limitar_prediccion(model.predict(X), oferta)


def metricas_monto(y_true, y_pred, oferta):
    y=np.asarray(y_true,dtype=float)
    pred=limitar_prediccion(y_pred,oferta)
    if len(y)==0:
        raise ValueError("No se pueden calcular métricas sin observaciones")
    error_total=float(pred.sum()-y.sum())
    return {"mae_soles":float(mean_absolute_error(y,pred)),
        "rmse_soles":float(np.sqrt(mean_squared_error(y,pred))),
        "sesgo_medio_soles":float(np.mean(pred-y)),
        "error_total_soles":error_total,
        "error_abs_total_soles":abs(error_total),
        "error_abs_total_pct":float(abs(error_total)/max(float(y.sum()),1e-9)*100),
        "monto_real_total_soles":float(y.sum()),
        "monto_estimado_total_soles":float(pred.sum())}


def GetBestModel(results, config=None):
    """Elige menor MAE temporal con predicción limitada; desempata por error total abs.

    `results` contiene un registro por combinación modelo/hiperparámetros.
    Los meses OOT nunca deben incluirse en esta lista.
    """
    if not results:
        raise ValueError("No hay resultados de HPO para seleccionar campeón")
    valid=[r for r in results if np.isfinite(r.get("mae_mean_soles",np.nan))]
    if not valid:
        raise ValueError("Ningún candidato tiene MAE temporal válido")
    return min(valid,key=lambda r:(r["mae_mean_soles"],r["abs_total_error_mean_soles"]))

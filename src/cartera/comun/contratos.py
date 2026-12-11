"""Contratos entre integrantes. Quien produce valida antes de escribir; quien consume, al leer."""
import numpy as np

# C2: salida de inferencia, un archivo por mes
COLS_SCORES = ["key_value", "partition", "p_toma", "monto_estimado", "p_cancela",
               "ganancia_esperada", "grupo_ejec"]
# C3: salida del monitoreo (un JSON por mes) que lee el tablero
CAMPOS_INDICADOR = ["modelo", "nivel", "indicador", "segmento", "valor", "referencia", "estado",
                    "tipo", "accion"]
MODELOS = {"propension", "monto", "fuga", "cartera"}
NIVELES = {"data_drift", "score_drift", "performance", "negocio", "operativo"}
ESTADOS = {"verde", "ambar", "rojo", "sin_dato"}
TIPOS = {"directo", "temprana", "preventiva"}
# C4: alertas tempranas derivadas de C3 (un JSON por mes, junto al monitoreo)
CAMPOS_ALERTA = ["periodo", "modelo", "nivel", "indicador", "segmento", "tipo", "valor_observado",
                 "referencia", "umbral_aplicado", "severidad", "motivo", "accion_recomendada", "fuente_config"]
SEVERIDADES = {"alta", "media"}


def validar_modelo(modelo):
    """C1: Pipeline registrado que recibe un DataFrame crudo y declara sus columnas."""
    if not hasattr(modelo, "feature_names_in_"):
        raise ValueError("El modelo debe exponer feature_names_in_")
    if not (hasattr(modelo, "predict_proba") or hasattr(modelo, "predict")):
        raise ValueError("El modelo debe tener predict o predict_proba")


def ganancia(p_toma, monto, p_cancela):
    """Ganancia esperada = P(toma) x monto estimado x (1 - P(cancela en 3 meses))."""
    return np.asarray(p_toma) * np.asarray(monto) * (1 - np.asarray(p_cancela))


def validar_scores(df, col_ganancia="ganancia_esperada"):
    cols = [col_ganancia if c == "ganancia_esperada" else c for c in COLS_SCORES]
    faltan = [c for c in cols if c not in df]
    if faltan:
        raise ValueError(f"Faltan columnas: {faltan}")
    if df.duplicated(["key_value", "partition"]).any():
        raise ValueError("Llave repetida")
    if df[cols].isna().any().any():
        raise ValueError("Hay nulos")
    if not (df["p_toma"].between(0, 1).all() and df["p_cancela"].between(0, 1).all()):
        raise ValueError("Probabilidades fuera de [0, 1]")
    if (df["monto_estimado"] < 0).any():
        raise ValueError("Monto negativo")
    if not np.allclose(df[col_ganancia], ganancia(df.p_toma, df.monto_estimado, df.p_cancela)):
        raise ValueError("La ganancia no coincide con la fórmula")
    if not df["grupo_ejec"].between(1, 10).all():
        raise ValueError("Grupos fuera de 1..10")


def validar_monitoreo(rep):
    """C3: {mes, indicadores: [...], migracion: [...], grupos: [...]}."""
    for k in ("mes", "indicadores", "migracion", "grupos"):
        if k not in rep:
            raise ValueError(f"Falta la clave {k}")
    for i in rep["indicadores"]:
        faltan = [c for c in CAMPOS_INDICADOR if c not in i]
        if faltan:
            raise ValueError(f"Indicador sin {faltan}")
        for campo, validos in (("modelo", MODELOS), ("nivel", NIVELES), ("estado", ESTADOS), ("tipo", TIPOS)):
            if i[campo] not in validos:
                raise ValueError(f"{campo} inválido: {i[campo]}")
        if i["estado"] in ("ambar", "rojo") and not i["accion"]:
            raise ValueError(f"Alerta sin acción: {i['indicador']}")
    for m in rep["migracion"]:
        if not {"modelo", "de", "a", "pct"} <= set(m):
            raise ValueError("migracion requiere modelo, de, a, pct")
    for g in rep["grupos"]:
        if not {"grupo", "clientes", "ganancia_esperada", "ganancia_real", "tasa_venta"} <= set(g):
            raise ValueError("grupos incompletos")


def validar_alertas(doc):
    """C4: {periodo, fuente, n_alertas, resumen, alertas: [...]}; cada alerta con acción recomendada."""
    for k in ("periodo", "fuente", "n_alertas", "resumen", "alertas"):
        if k not in doc:
            raise ValueError(f"Falta la clave {k}")
    if doc["n_alertas"] != len(doc["alertas"]):
        raise ValueError("n_alertas no coincide con la lista de alertas")
    for a in doc["alertas"]:
        faltan = [c for c in CAMPOS_ALERTA if c not in a]
        if faltan:
            raise ValueError(f"Alerta sin {faltan}")
        if a["periodo"] != doc["periodo"]:
            raise ValueError("Alerta de otro periodo")
        for campo, validos in (("modelo", MODELOS), ("nivel", NIVELES), ("tipo", TIPOS),
                               ("severidad", SEVERIDADES)):
            if a[campo] not in validos:
                raise ValueError(f"{campo} inválido: {a[campo]}")
        if not a["accion_recomendada"]:
            raise ValueError(f"Alerta sin acción: {a['indicador']}")

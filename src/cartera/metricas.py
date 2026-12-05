"""Cálculos puros del monitoreo (solo numpy y pandas)."""
import numpy as np
import pandas as pd

EPS = 1e-6


def auc(y, p):
    """AUC por rangos (Mann-Whitney), con empates."""
    y = np.asarray(y)
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def perfil(serie, bins=10, max_categorias=20):
    """Cortes y proporciones de referencia de una variable (los nulos son un tramo propio)."""
    s = pd.Series(serie)
    if pd.api.types.is_numeric_dtype(s):
        q = np.unique(s.dropna().quantile(np.linspace(0, 1, bins + 1)).to_numpy())
        p = {"tipo": "num", "cortes": q[1:-1].tolist()}
        if len(q) <= 2:  # variable casi constante o binaria: se separa por valor
            p = {"tipo": "cat", "categorias": s.value_counts().head(max_categorias).index.tolist()}
    else:
        p = {"tipo": "cat", "categorias": s.value_counts().head(max_categorias).index.tolist()}
    p["prop"] = proporciones(s, p).tolist()
    return p


def tramos(serie, p):
    """Índice de tramo de cada fila; el último es 'nulo' y el penúltimo 'otros' (categóricas)."""
    s = pd.Series(serie).reset_index(drop=True)
    if p["tipo"] == "num":
        idx = np.searchsorted(np.asarray(p["cortes"], float), s.to_numpy(float), side="left")
        n = len(p["cortes"]) + 2
    else:
        mapa = {v: i for i, v in enumerate(p["categorias"])}
        idx = s.map(mapa).fillna(len(mapa)).to_numpy(int)
        n = len(mapa) + 2
    return np.where(s.isna(), n - 1, idx).astype(int), n


def proporciones(serie, p):
    idx, n = tramos(serie, p)
    return np.bincount(idx, minlength=n) / max(len(idx), 1)


def psi(ref, act):
    r, a = np.clip(ref, EPS, None), np.clip(act, EPS, None)
    return float(np.sum((a - r) * np.log(a / r)))


def importancia(modelo_predecir, X, semilla=42):
    """Importancia por permutación: cuánto cambia la predicción al desordenar cada variable."""
    rng = np.random.default_rng(semilla)
    base = np.asarray(modelo_predecir(X), float)
    imp = {}
    for c in X.columns:
        Xp = X.copy()
        Xp[c] = X[c].to_numpy()[rng.permutation(len(X))]
        imp[c] = float(np.mean(np.abs(np.asarray(modelo_predecir(Xp), float) - base)))
    total = sum(imp.values())
    return {c: (v / total if total > 0 else 1 / len(imp)) for c, v in imp.items()}


def migracion(previo, actual, cortes):
    """Matriz (% por fila) entre buckets de score; previo y actual son Series indexadas por cliente."""
    j = pd.concat([previo.rename("a"), actual.rename("b")], axis=1, join="inner")
    n = len(cortes) + 1
    de = np.searchsorted(cortes, j.a.to_numpy()) + 1
    a = np.searchsorted(cortes, j.b.to_numpy()) + 1
    m = pd.crosstab(de, a, normalize="index") * 100
    return m.reindex(index=range(1, n + 1), columns=range(1, n + 1), fill_value=0.0)


def orden_grupos(tasas):
    """% de pares (superior, inferior) en que el grupo superior vende más. tasas[0] = grupo 1."""
    pares = [(tasas[i] > tasas[j]) for i in range(len(tasas)) for j in range(i + 1, len(tasas))]
    return 100 * float(np.mean(pares)) if pares else np.nan


def estado(gravedad, umbral):
    """gravedad: mayor es peor."""
    if gravedad is None or not np.isfinite(gravedad):
        return "sin_dato"
    return "rojo" if gravedad >= umbral["rojo"] else "ambar" if gravedad >= umbral["ambar"] else "verde"

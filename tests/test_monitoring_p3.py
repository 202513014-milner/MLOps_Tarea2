import json
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.drift import (
    ajustar_referencia_categorica,
    ajustar_referencia_numerica,
    comparar_con_referencia,
    matriz_transicion,
    nivel_alerta,
    psi_kl,
)


def test_psi_kl_cero_con_distribuciones_iguales():
    psi, kl = psi_kl([50, 50], [50, 50])
    assert psi == pytest.approx(0.0)
    assert kl == pytest.approx(0.0)


def test_psi_kl_detectan_cambio():
    psi, kl = psi_kl([80, 20], [20, 80])
    assert psi > 0
    assert kl > 0


def test_niveles_de_alerta():
    assert nivel_alerta(0.05, moderado=0.10, alto=0.25) == "estable"
    assert nivel_alerta(0.10, moderado=0.10, alto=0.25) == "moderado"
    assert nivel_alerta(0.25, moderado=0.10, alto=0.25) == "alto"


def test_comparacion_numerica_y_categorica():
    perfil_num = ajustar_referencia_numerica([1, 2, 3, 4], bins=2)
    igual = comparar_con_referencia(perfil_num, [1, 2, 3, 4])
    distinto = comparar_con_referencia(perfil_num, [8, 9, 10, 11])

    assert igual["psi"] == pytest.approx(0.0)
    assert igual["kl"] == pytest.approx(0.0)
    assert distinto["psi"] > 0
    assert distinto["kl"] > 0

    perfil_cat = ajustar_referencia_categorica(["A", "A", "B", "B"])
    resultado_cat = comparar_con_referencia(
        perfil_cat, ["A", "A", "B", "B"]
    )
    assert resultado_cat["psi"] == pytest.approx(0.0)
    assert resultado_cat["kl"] == pytest.approx(0.0)


def test_matriz_transicion_diagonal():
    t = matriz_transicion([0, 1, 2, 2], [0, 1, 2, 3], n=4)
    assert t["clientes_comunes"] == 4
    assert t["persistencia_diagonal"] == pytest.approx(0.75)
    assert t["salto_medio_decil"] == pytest.approx(0.25)


def _cfg_sintetico(tmp_path, input_dir, output_dir):
    return {
        "input_dir": str(input_dir), "output_dir": str(output_dir), "target_col": "target",
        "inference": {"months": ["p7", "p8"], "output_subdir": "inference", "id_col": "id", "date_col": "p_fecinformacion"},
        "postprocessing": {
            "amount_col": "monto", "contact_col": "prob_value_contact", "contact_fill": 1e-6,
            "freshness_col": "grp_campecs06m",
            "freshness_prob": {"G1": 0.066, "G2": 0.028, "G3": 0.022, "G4": 0.008, "default": 0.004},
            "dist_ge": [0, 0.035, 0.087, 0.237, 0.393, 0.529, 0.664, 0.787, 0.862, 0.95, 1.0],
        },
        "monitoring": {
            "ks": {"warn": 0.05, "alarm": 0.10}, "reference_files": ["p6_extrac.csv"], "bins": 5, "max_categories": 10, "epsilon": 1e-6,
            "psi": {"warn": 0.10, "alarm": 0.25}, "kl": {"warn": 0.10, "alarm": 0.25}, "score_bins": 10,
            "volume_deviation": {"warn": 0.25, "alarm": 0.5},
            "plan_accion": {"estable": "a", "moderado": "b", "alto": "c"},
        },
    }


def test_monitoreo_tres_dimensiones_y_enlace(tmp_path, monkeypatch):
    cliente = SimpleNamespace(set_tag=Mock())
    mf = types.ModuleType("mlflow")
    mf.log_metrics, mf.log_artifact, mf.set_tags = Mock(), Mock(), Mock()
    tf = types.ModuleType("mlflow.tracking")
    tf.MlflowClient = lambda: cliente
    mf.tracking = tf
    monkeypatch.setitem(sys.modules, "mlflow", mf)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tf)
    for nombre in ("src.tracking", "src.inference", "src.monitoring_p3"):
        monkeypatch.delitem(sys.modules, nombre, raising=False)
    import src.inference as inference
    import src.monitoring_p3 as monitoring

    rng = np.random.default_rng(0)
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    carpeta = output_dir / "inference" / "p7" / "corrida-test"
    input_dir.mkdir()
    carpeta.mkdir(parents=True)

    def mes(n, desplazo):
        return pd.DataFrame({
            "id": [str(i) for i in range(n)], "x": rng.normal(desplazo, 1, n), "monto": rng.uniform(1, 1000, n),
            "prob_value_contact": rng.uniform(0, 1, n), "grp_campecs06m": rng.choice(["G1", "G2", "G5"], n),
            "p_fecinformacion": "2022-09", "target": rng.integers(0, 2, n),
        })

    ref, act = mes(400, 0.0), mes(400, 3.0)
    ref.to_csv(input_dir / "p6_extrac.csv", index=False)
    act.drop(columns="target").to_pickle(carpeta / "datos.pkl")
    p = 1 / (1 + np.exp(-act["x"].to_numpy()))
    pd.DataFrame({"id": act["id"], "prob": p, "puntuacion_tlv": p, "grupo_ejec_tlv": 1}).to_csv(
        carpeta / "scores_clientes.csv", index=False)
    (carpeta / "compute_logs.json").write_text(json.dumps({"t": {"wall_seconds": 1.0, "ram_rss_mb_max": 5.0}}))
    (carpeta / "inference_context.json").write_text(json.dumps({
        "mes": "p7", "key": "corrida-test", "model_name": "m", "model_version": "1", "data_hash": "h",
        "inference_run_id": "inference-run-test"}))

    class Prep:
        def transform(self, d):
            return d[["x"]].to_numpy()

    class Est:
        def predict_proba(self, m):
            q = 1 / (1 + np.exp(-np.asarray(m)[:, 0]))
            return np.column_stack([1 - q, q])

    champion = SimpleNamespace(feature_names_in_=["x", "monto", "prob_value_contact", "grp_campecs06m"], named_steps={"preprocessing": Prep(), "model": Est()})
    monkeypatch.setattr(inference, "cargar_champion", lambda cfg: champion)

    @contextmanager
    def run_falso(*a, **k):
        yield SimpleNamespace(info=SimpleNamespace(run_id="monitor-run-test"))

    monkeypatch.setattr(monitoring, "run_rastreado", run_falso)
    cfg = _cfg_sintetico(tmp_path, input_dir, output_dir)
    res = monitoring.monitorear_desde_contexto(cfg, mes="p7", key="corrida-test")
    rep = json.loads((carpeta / "monitoring_report.json").read_text(encoding="utf-8"))

    assert (output_dir / "inference" / "referencia_cortes.json").exists()  # cortes guardados como artefacto
    assert rep["reentrena_modelo"] is False and res["monitoring_run_id"] == "monitor-run-test"
    assert set(rep["semaforo"]) == {"datos", "calidad_predictiva", "tecnologica"}
    assert rep["semaforo"]["datos"] == "alto" and rep["estado_general"] == "alto" and rep["plan_accion"] == "c"
    cp = rep["calidad_predictiva"]
    assert len(cp["deciles"]["actual"]) == 10 and len(cp["grupos_ejec_tlv"]["actual"]) == 10
    assert cp["transicion_deciles"]["mes_previo"] == "referencia"
    assert cp["transicion_deciles"]["clientes_comunes"] > 0
    assert rep["ks"]["disponible"] and "x" in rep["ks"]["variables"] and "nivel" in cp["deciles"]
    assert rep["tecnologica"]["filas"] == 400 and rep["tecnologica"]["compute_logs_disponibles"]
    assert {"psi_prob", "kl_prob", "psi_grupos", "kl_grupos", "psi_var.x", "kl_var.x", "tiempo_seg.t", "ram_rss_mb_max"} <= set(mf.log_metrics.call_args.args[0])
    assert cliente.set_tag.call_args.args == ("inference-run-test", "monitoring_run_id", "monitor-run-test")


def test_shap_agrupa_dummies_y_prioriza():
    catboost = pytest.importorskip("catboost")
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from src.explicabilidad import importancia_shap, resumen_shap

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=300), "g": rng.choice(["a", "b", "c"], 300), "ruido": rng.normal(size=300)})
    y = (X["x"] + (X["g"] == "a") > 0.5).astype(int)
    prep = ColumnTransformer([("num", Pipeline([("scale", StandardScaler())]), ["x", "ruido"]),
                              ("cat", Pipeline([("ohe", OneHotEncoder(sparse_output=False))]), ["g"])])
    champion = Pipeline([("preprocessing", prep), ("model", catboost.CatBoostClassifier(
        iterations=30, depth=3, verbose=False, allow_writing_files=False))]).fit(X, y)

    imp = importancia_shap(champion, X, tamano=100)
    assert set(imp) == {"x", "g", "ruido"} and imp["x"] > imp["ruido"]
    variables = {c: {"psi": 0.3, "nivel": "alto" if c == "x" else "estable"} for c in imp}
    assert resumen_shap(imp, imp, variables, top=2)["alertas_prioritarias"] == ["x"]


def test_psi_ponderado_por_shap():
    from src.explicabilidad import resumen_shap

    ref = {"a": 3.0, "b": 1.0}
    r = resumen_shap(ref, ref, {"a": {"psi": 0.2, "nivel": "moderado"}, "b": {"psi": 0.6, "nivel": "alto"}})
    assert r["psi_ponderado"] == pytest.approx(0.75 * 0.2 + 0.25 * 0.6)
    assert sum(v["peso"] for v in r["variables"].values()) == pytest.approx(1.0)
    assert r["ranking_ponderado"] == ["a", "b"]


def test_extras_ks_etapas_y_semaforo_tecnico(tmp_path):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from src.monitoring_extras import drift_preprocesado, perfiles_preprocesados, prueba_ks, semaforo_tecnico

    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 500), "g": rng.choice(["a", "b"], 500, p=[0.9, 0.1])})
    act = pd.DataFrame({"x": rng.normal(2, 1, 500), "g": rng.choice(["a", "b"], 500, p=[0.1, 0.9])})
    prep = ColumnTransformer([("num", Pipeline([("s", StandardScaler())]), ["x"]),
                              ("cat", Pipeline([("ohe", OneHotEncoder(sparse_output=False))]), ["g"])]).fit(ref)
    champion = SimpleNamespace(named_steps={"preprocessing": prep})
    variables = {c: {"psi": 1.0, "nivel_psi": "alto"} for c in ref}
    perfiles = perfiles_preprocesados(champion, ref, 10, 20)
    r = drift_preprocesado(champion, act, perfiles, variables, 1e-6, {"warn": 0.1, "alarm": 0.25})
    assert sorted(r["etapa_del_drift"]["ambas"]) == ["g", "x"]  # las dummies no quedan ciegas

    ks = prueba_ks(ref, act, ref["x"], act["x"], variables, {"warn": 0.05, "alarm": 0.10})
    assert ks["comparacion"]["ambas"] == ["x"] and ks["score"]["nivel_ks"] == "alto"

    cfg = {"inference": {"months": ["p7", "p8"]}, "monitoring": {}}
    base = tmp_path / "base.json"
    logs = {"t": {"wall_seconds": 10, "ram_rss_mb_max": 100, "cpu_cores_equiv_max": 1, "cpu_cores_logical": 8}}
    _, n7 = semaforo_tecnico(cfg, logs, ["202209"] * 3, base, "p7")
    assert set(n7.values()) == {"estable"} and base.exists()
    logs["t"]["wall_seconds"] = 25
    _, n8 = semaforo_tecnico(cfg, logs, ["202210", "202211"], base, "p8")
    assert n8["tiempo"] == "alto" and n8["rango_fechas"] == "alto"

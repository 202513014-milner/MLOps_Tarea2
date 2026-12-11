import json

import numpy as np
import pandas as pd

from src.cartera import comun_io as io
from src.cartera import inferencia, metricas as mt, monitoreo


def test_metricas_basicas():
    assert mt.auc([0, 0, 1, 1], [.1, .2, .8, .9]) == 1.0
    assert mt.psi([.5, .5], [.5, .5]) == 0
    assert mt.orden_grupos([3, 2, 1]) == 100


def test_grupo_1_es_el_5_por_ciento_superior():
    dist = io.cargar_config()["cartera_inferencia"]["grupos_dist"]
    g = inferencia.asignar_grupos(np.arange(1000), dist)
    assert (g == 1).sum() == 50 and g.iloc[-1] == 1 and g.iloc[0] == 10


def _rep(valor, estado="verde"):
    return {"indicadores": [monitoreo.ind("fuga", "score_drift", "psi_score", valor, 0, estado, valor, 0.25)]}


def test_alerta_preventiva():
    assert monitoreo.alertas_preventivas([_rep(.05), _rep(.11), _rep(.18)])[0]["tipo"] == "preventiva"
    assert not monitoreo.alertas_preventivas([_rep(.05), _rep(.18), _rep(.11)])
    assert not monitoreo.alertas_preventivas([_rep(.10), _rep(.20), _rep(.30, "rojo")])


def test_alerta_preventiva_de_negocio():
    def rep(caida):
        return {"indicadores": [monitoreo.ind("cartera", "negocio", "ganancia_top20", 1 - caida, 1.0, "verde",
                                              caida, 0.10)]}
    alerta = monitoreo.alertas_preventivas([rep(.03), rep(.06), rep(.09)])[0]
    assert "límite de caída (10%)" in alerta["accion"]


def test_cada_alerta_tiene_accion():
    for nombre, (ambar, rojo) in monitoreo.ACCIONES.items():
        assert rojo and monitoreo.accion(nombre, "rojo")
        assert ambar or nombre in ("relacion_target", "llegada_datos")
        assert monitoreo.accion(nombre, "verde") == ""


def test_flujo_completo_con_mes_nuevo(tmp_path):
    rng = np.random.default_rng(0)
    for m in list(range(1, 8)) + [13, 12]:
        n = 600
        base = pd.DataFrame({"key_value": [f"k{i}" for i in range(n)], "partition": f"p{m}",
                             "monto": rng.integers(1000, 40000, n), "ingreso_neto": rng.normal(3000, 500, n),
                             "target": rng.binomial(1, .5, n),
                             "p_fecinformacion": f"{2025 + (m - 1) // 12}{(m - 1) % 12 + 1:02d}01"})
        base.to_csv(tmp_path / f"p{m}_extrac.csv", index=False)
        ll = base[["key_value", "partition"]]
        ll.assign(x=1).to_csv(tmp_path / f"p{m}_data_extra.csv", index=False)
        ll.assign(monto_aceptado=base.target * 5000,
                  cancela_3m=np.where(base.target == 1, rng.binomial(1, .2, n), np.nan)
                  ).to_csv(tmp_path / f"p{m}_targets_extra.csv", index=False)
    cfg = io.cargar_config()
    cfg.update(input_dir=str(tmp_path), output_dir=str(tmp_path / "out"))
    cfg["cartera_inferencia"]["usar_simulados"] = True
    for mes in ("p7", "p13"):  # p13: mes nuevo sin tocar código
        rep = json.loads(monitoreo.monitorear_mes(cfg, mes).read_text(encoding="utf-8"))
        assert rep["simulado"] and set(rep["diagnostico"]) == {"propension", "monto", "fuga"}
    from src.cartera import tablero

    assert tablero.generar(cfg).is_file()  # el tablero encuentra los JSON del monitoreo


def test_envoltorio_de_monto_sin_columnas():
    class Interno:
        feature_names_in_ = np.array(["monto", "ingreso_neto"])

    class Envoltorio:
        estimator = Interno()

    assert list(io.completar_columnas(Envoltorio()).feature_names_in_) == ["monto", "ingreso_neto"]



def test_correccion_de_balanceo():
    from src.cartera import comun_io as io
    p = [0.1, 0.5, 0.9]
    q = io.corregir_balanceo(p, 0.0328)
    assert abs(q[1] - 0.0328) < 1e-12
    assert list(q) == sorted(q) and all(q < p)


def test_correcciones_identifican_scores_viejos():
    from types import SimpleNamespace

    from src.cartera import inferencia
    modelos = {"propension": (SimpleNamespace(prevalencia_real_=0.03), {}), "monto": (SimpleNamespace(), {})}
    assert inferencia.correcciones(modelos) == {"propension": 0.03, "monto": None}


def test_duracion_no_compara_contra_la_corrida_que_construye_la_referencia():
    from src.cartera import monitoreo as mo
    cm = {"tiempo_ratio": {"ambar": 1.5, "rojo": 2.0}}
    primera = {"segundos_total": 200, "construyo_referencia": True}
    normal = {"segundos_total": 50, "construyo_referencia": False}
    lenta = {"segundos_total": 120, "construyo_referencia": False}
    assert mo.duracion(cm, primera, [])["estado"] == "sin_dato"
    assert mo.duracion(cm, normal, [{"operativo": primera}])["estado"] == "verde"
    assert mo.duracion(cm, lenta, [{"operativo": primera}, {"operativo": normal}])["estado"] == "rojo"

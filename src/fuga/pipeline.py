"""Entrenamiento del modelo de fuga: mismo esqueleto del parcial, adaptado a cancela_3m.

Etapas: validate_data → prepare_data → hpo_model (x9) → select_hpo → train → get_best_model
        → calibrate → backtesting → register_champion → generate_report
Se reutiliza sin modificar: crear_pipeline y definir_modelos_hpo (src.hpo), GetBestModel (src.training),
trazabilidad (src.provenance), tracking (src.tracking) y la base de datos de cartera.

Uso local:  python -m src.fuga.pipeline [--prueba]
"""
import argparse
import contextlib
import hashlib
import io
import json
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.cartera.cohortes import huella_cohorte
from src.cartera.comun import datos
from src.evaluation import obtener_scores
from src.fuga.modelo import ModeloFugaCalibrado, ajustar_calibrador, puntaje
from src.hpo import _sugerir, crear_pipeline, definir_modelos_hpo
from src.ops_metrics import calcular_decay
from src.provenance import hash_config, hash_datos, sha256_file
from src.tracking import run_rastreado
from src.training import GetBestModel

ROOT = Path(__file__).resolve().parents[2]
MODELOS = ["xgb", "lgbm", "catb", "logistic_regression", "random_forest", "ridge_classifier",
           "adaboost", "gradient_boosting_sklearn", "extra_trees"]
TARGET = "cancela_3m"
COLS_INTERES = ["monto_aceptado", "tea", "plazo_meses"]


# ---------------------------------------------------------------- configuración
def _yaml(path):
    path = Path(path)
    return yaml.safe_load((path if path.is_absolute() else ROOT / path).read_text(encoding="utf-8"))


def cargar_config(path="config/fuga.yaml", n_trials=None, sample_fraction=None):
    import os
    cfg = _yaml(path)
    base = _yaml("config/config.yaml")
    cfg["input_dir"] = os.environ.get("DATA_INPUT_DIR", cfg["input_dir"])
    cfg["output_dir"] = os.environ.get("DATA_OUTPUT_DIR", cfg["output_dir"])
    for k in ("input_dir", "output_dir"):
        if not Path(cfg[k]).is_absolute():
            cfg[k] = str(ROOT / cfg[k])
    cfg["cartera"] = base["cartera"]
    cfg["cartera_entrenamiento"] = base["cartera_entrenamiento"]
    cfg["espacios"] = base["hpo"]["optuna"]["spaces"]
    cfg["cols_categoricas_ohe"] = base.get("cols_categoricas_ohe", [])
    cfg["cols_categoricas_label"] = base.get("cols_categoricas_label", [])
    completo = (cfg["hpo"]["n_trials"], cfg["sample_fraction"])
    if n_trials:
        cfg["hpo"]["n_trials"] = int(n_trials)
    if sample_fraction:
        cfg["sample_fraction"] = float(sample_fraction)
    # Una corrida reducida nunca toca el campeón real.
    cfg["modo_prueba"] = cfg["hpo"]["n_trials"] < completo[0] or cfg["sample_fraction"] < 1.0
    return cfg


def _meses(cfg):
    return list(cfg["train_meses"]) + list(cfg["backtest_meses"])


def _archivos(cfg):
    return [f"{m}_{s}.csv" for m in _meses(cfg) for s in ("extrac", "data_extra", "targets_extra")]


def hash_codigo():
    files = sorted([*ROOT.glob("src/*.py"), *ROOT.glob("src/fuga/*.py"), *ROOT.glob("src/cartera/comun/*.py"),
                    ROOT / "dags" / "fuga_training_dag.py"])
    return hashlib.sha256("|".join(sha256_file(f) for f in files if f.is_file()).encode()).hexdigest()


def run_key(cfg):
    efectivo = {k: v for k, v in cfg.items() if k not in ("input_dir", "output_dir")}
    data = hash_datos(cfg["input_dir"], _archivos(cfg),
                      Path(cfg["output_dir"]) / "fuga" / ".hash_cache.json")["data_hash"]
    clave = hashlib.sha256(f"{data}|{hash_config(efectivo)}|{hash_codigo()}".encode()).hexdigest()[:16]
    return f"fuga-{'prueba-' if cfg['modo_prueba'] else ''}{clave}", data


def _dir(cfg, key):
    d = Path(cfg["output_dir"]) / "fuga" / key
    d.mkdir(parents=True, exist_ok=True)
    return d


def _leer(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _escribir(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(path)


def _rastreo(cfg, etapa, key, modelo=None):
    info = _leer(_dir(cfg, key) / "validate_data.json")
    return run_rastreado(cfg, etapa, key, modelo=modelo, data_hash=info["data_hash"],
                         tags_extra={"codigo_fuga_hash": hash_codigo(), "modo_prueba": str(cfg["modo_prueba"])})


# ---------------------------------------------------------------- datos
def leer_mes(cfg, mes):
    """Compradores del mes con cancela_3m conocido, y las columnas predictoras."""
    df = datos.cargar_particion(cfg["input_dir"], mes)
    targets = pd.read_csv(Path(cfg["input_dir"]) / f"{mes}_targets_extra.csv", nrows=0).columns
    targets = [c for c in targets if c not in datos.LLAVES]
    feats = datos.columnas_features(df, cfg, targets)
    filas = datos.filas_entrenamiento(df, "fuga").reset_index(drop=True)
    return filas, feats


def interes_en_riesgo(df):
    """Aproximación para comparar modelos: monto x TEA x plazo en años (no es cifra contable)."""
    v = df["monto_aceptado"] * df["tea"] * df["plazo_meses"] / 12
    return v.fillna(0).to_numpy(dtype=float)


def captura_interes(y, scores, interes, fraccion):
    """Del interés en riesgo de quienes cancelan, fracción que queda en el top de mayor probabilidad."""
    y, interes = np.asarray(y), np.asarray(interes, dtype=float)
    total = interes[y == 1].sum()
    if total <= 0:
        return None
    k = max(1, int(round(len(y) * fraccion)))
    top = np.argsort(-np.asarray(scores), kind="mergesort")[:k]
    return float(interes[top][y[top] == 1].sum() / total)


def validate_data(cfg, key, data_hash):
    faltan = [f for f in _archivos(cfg) if not (Path(cfg["input_dir"]) / f).is_file()]
    if faltan:
        raise ValueError(f"Faltan archivos en {cfg['input_dir']}: {faltan}")
    from src.tracking import configurar
    configurar(cfg)  # si MLflow no responde, fallar aquí y no después de horas de búsqueda
    resumen, columnas = {}, None
    for mes in _meses(cfg):
        df, feats = leer_mes(cfg, mes)
        falta = [c for c in COLS_INTERES + [TARGET] if c not in df]
        if falta:
            raise ValueError(f"{mes}: faltan columnas {falta}")
        if set(df[TARGET].unique()) != {0, 1}:
            raise ValueError(f"{mes}: {TARGET} debe tener las clases 0 y 1")
        if columnas is None:
            columnas = feats
        elif set(feats) != set(columnas):
            raise ValueError(f"{mes}: columnas distintas: {sorted(set(feats) ^ set(columnas))}")
        resumen[mes] = {"compradores": len(df), "tasa_cancela": float(df[TARGET].mean()),
                        "sin_dato_interes": int(df[COLS_INTERES].isna().any(axis=1).sum())}
    if cfg.get("variables"):  # selección SHAP: deben ser parte de las variables válidas
        sobran = [c for c in cfg["variables"] if c not in columnas]
        if sobran:
            raise ValueError(f"Variables seleccionadas que no existen o no son válidas: {sobran}")
        columnas = list(cfg["variables"])
    prohibidas = set(columnas) & (set(datos.COLUMNAS_FUTURAS) | set(cfg["cartera"]["no_features"]))
    if prohibidas:
        raise ValueError(f"Columnas con información futura o identificadores: {prohibidas}")
    out = {"data_hash": data_hash, "meses": resumen, "columnas": columnas, "n_columnas": len(columnas)}
    _escribir(_dir(cfg, key) / "validate_data.json", out)
    print(f"{len(columnas)} variables | " + ", ".join(f"{m}: {r['compradores']} ({r['tasa_cancela']:.1%})"
                                                      for m, r in resumen.items()))
    return out


def prepare_data(cfg, key):
    destino = _dir(cfg, key) / "dataset.joblib"
    if destino.is_file():
        return
    meses = {}
    for mes in _meses(cfg):
        df, _ = leer_mes(cfg, mes)
        if cfg["sample_fraction"] < 1 and mes in cfg["train_meses"]:
            df = (df.groupby(TARGET, group_keys=False)
                  .sample(frac=cfg["sample_fraction"], random_state=cfg["random_seed"]).reset_index(drop=True))
        meses[mes] = df
    joblib.dump(meses, destino)


def _datos(cfg, key):
    meses = joblib.load(_dir(cfg, key) / "dataset.joblib")
    return meses, _leer(_dir(cfg, key) / "validate_data.json")["columnas"]


def cortes(cfg):
    """Ventana creciente con rezago: para validar el mes M se entrena solo con meses hasta M - rezago,
    los únicos cuya respuesta de cancela_3m ya se conocía en M."""
    salida = []
    for valida in cfg["validacion_meses"]:
        entrenan = [m for m in cfg["train_meses"] if int(m[1:]) <= int(valida[1:]) - cfg["rezago_meses"]]
        if not entrenan:
            raise ValueError(f"{valida}: no hay meses de entrenamiento respetando el rezago")
        salida.append((entrenan, valida))
    return salida


def _juntar(meses, cuales):
    return pd.concat([meses[m] for m in cuales], ignore_index=True)


def nuevo_pipeline(cfg, nombre, X, y, params):
    """Balanceo como en el parcial: 7 con pesos; AdaBoost y Gradient Boosting sin ellos."""
    ratio = float((y == 0).sum() / (y == 1).sum())
    estimador = definir_modelos_hpo(cfg["random_seed"], ratio)[nombre]
    return crear_pipeline(X, estimador, cfg).set_params(**{f"model__{k}": v for k, v in params.items()})


# ---------------------------------------------------------------- HPO y selección
def _validar(cfg, meses, cols, nombre, params):
    top = cfg["business_metric"]["top_fraction"]
    folds, oof_z, oof_y = [], [], []
    for entrenan, valida in cortes(cfg):
        tr, va = _juntar(meses, entrenan), meses[valida]
        y_tr, y_va = tr[TARGET].astype(int), va[TARGET].astype(int)
        m = nuevo_pipeline(cfg, nombre, tr[cols], y_tr, params).fit(tr[cols], y_tr)
        s = obtener_scores(m, va[cols])
        folds.append({"mes": valida, "entrena": entrenan,
                      "auc": float(roc_auc_score(y_va, s)),
                      "auc_train": float(roc_auc_score(y_tr, obtener_scores(m, tr[cols])))})
        oof_z.append(puntaje(m, va[cols]))
        oof_y.append(y_va.to_numpy())
    # Métrica de negocio: orden por P(cancela) calibrada x interés en riesgo. Cada modelo se calibra
    # igual (sigmoide sobre sus predicciones de p4-p6) para que el producto sea comparable.
    cal = ajustar_calibrador(np.concatenate(oof_z), np.concatenate(oof_y))
    for fold, z, y_va in zip(folds, oof_z, oof_y):
        interes = interes_en_riesgo(meses[fold["mes"]])
        prob = cal.predict_proba(z.reshape(-1, 1))[:, 1]
        fold["captura"] = captura_interes(y_va, prob * interes, interes, top)
        fold["captura_solo_prob"] = captura_interes(y_va, prob, interes, top)
        fold["captura_solo_interes"] = captura_interes(y_va, interes, interes, top)
        fold["sensibilidad"] = {f"{f:.2f}": captura_interes(y_va, prob * interes, interes, f)
                                for f in cfg["sensibilidad_top"]}
    return folds, np.concatenate(oof_z), np.concatenate(oof_y)


def hpo_model(cfg, key, nombre):
    destino = _dir(cfg, key) / f"hpo_{nombre}.json"
    if destino.is_file():  # la búsqueda ya está hecha: solo falta (o se repite) el registro
        _registrar_hpo(cfg, key, nombre, _leer(destino))
        return
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    meses, cols = _datos(cfg, key)
    inicio = time.perf_counter()

    def objetivo(trial):
        params = {p: _sugerir(trial, p, spec) for p, spec in cfg["espacios"][nombre].items()}
        aucs = []
        for entrenan, valida in cortes(cfg):
            tr, va = _juntar(meses, entrenan), meses[valida]
            y_tr = tr[TARGET].astype(int)
            m = nuevo_pipeline(cfg, nombre, tr[cols], y_tr, params).fit(tr[cols], y_tr)
            aucs.append(roc_auc_score(va[TARGET].astype(int), obtener_scores(m, va[cols])))
        print(f"[{nombre}] trial {trial.number}: AUC {np.mean(aucs):.4f}", flush=True)
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg["random_seed"]))
    study.optimize(objetivo, n_trials=cfg["hpo"]["n_trials"], timeout=cfg["hpo"]["timeout_seconds"])
    params = dict(study.best_params)
    folds, z, y = _validar(cfg, meses, cols, nombre, params)
    auc = float(np.mean([f["auc"] for f in folds]))
    auc_train = float(np.mean([f["auc_train"] for f in folds]))
    perf = {"auc_train": auc_train, "auc_test": auc, "auc": auc, "gini": 2 * auc - 1,
            "decay_percent": calcular_decay(auc_train, auc),
            "interest_capture_top_k": float(np.mean([f["captura"] for f in folds])),
            "captura_solo_prob": float(np.mean([f["captura_solo_prob"] for f in folds])),
            "captura_solo_interes": float(np.mean([f["captura_solo_interes"] for f in folds])),
            **{f"captura_top_{int(f * 100)}": float(np.mean([x["sensibilidad"][f"{f:.2f}"] for x in folds]))
               for f in cfg["sensibilidad_top"]}}
    joblib.dump({"z": z, "y": y}, _dir(cfg, key) / f"oof_{nombre}.joblib")
    res = {"modelo": nombre, "params": params, "performance": perf, "folds": folds,
           "n_trials": len(study.trials), "segundos": time.perf_counter() - inicio}
    _escribir(destino, res)  # antes de MLflow: un fallo de conexión no pierde la búsqueda
    _registrar_hpo(cfg, key, nombre, res)


def _registrar_hpo(cfg, key, nombre, res):
    with _rastreo(cfg, "hpo", key, nombre):
        mlflow.log_params({f"mejor.{k}": v for k, v in res["params"].items()})
        mlflow.log_metrics({k: v for k, v in res["performance"].items() if v is not None})
        mlflow.log_dict(res, "hpo/resultado.json")


def select_hpo(cfg, key):
    res = {m: _leer(_dir(cfg, key) / f"hpo_{m}.json") for m in MODELOS}
    _escribir(_dir(cfg, key) / "select_hpo.json", res)


def train(cfg, key):
    """Reemplaza al benchmark del parcial: reentrena los 9 con p1-p6 y mide su tiempo."""
    destino = _dir(cfg, key) / "train.json"
    if destino.is_file():
        return
    meses, cols = _datos(cfg, key)
    full = _juntar(meses, cfg["train_meses"])
    y = full[TARGET].astype(int)
    res = _leer(_dir(cfg, key) / "select_hpo.json")
    for nombre, r in res.items():
        t0 = time.perf_counter()
        m = nuevo_pipeline(cfg, nombre, full[cols], y, r["params"]).fit(full[cols], y)
        r["performance"]["training_time_segs"] = time.perf_counter() - t0
        joblib.dump(m, _dir(cfg, key) / f"modelo_{nombre}.joblib")
    _escribir(destino, res)


def get_best_model(cfg, key):
    res = _leer(_dir(cfg, key) / "train.json")
    modelos = {n: {"model": None, "performance": r["performance"]} for n, r in res.items()}
    nombre, _, _ = GetBestModel(modelos, cfg)
    forzado = False
    if nombre is None:
        if not cfg["modo_prueba"]:
            raise ValueError("Ningún modelo pasa AUC mínimo y decay máximo: revisar antes de relajar filtros. "
                             + json.dumps({n: {k: round(r['performance'][k], 4) for k in
                                               ('auc_test', 'decay_percent')} for n, r in res.items()}))
        nombre = max(res, key=lambda n: res[n]["performance"]["auc_test"])
        forzado = True  # solo para comprobar que el DAG llega al final
    # ¿La elección depende del corte? (informativo, no cambia el campeón)
    sensibilidad = {}
    for f in cfg["sensibilidad_top"]:
        alt = {n: {"model": None, "performance": {**r["performance"], "interest_capture_top_k":
               r["performance"][f"captura_top_{int(f * 100)}"]}} for n, r in res.items()}
        with contextlib.redirect_stdout(io.StringIO()):  # no confundir el log de la elección real
            sensibilidad[f"{int(f * 100)}%"] = GetBestModel(alt, cfg)[0]
    _escribir(_dir(cfg, key) / "get_best_model.json",
              {"campeon": nombre, "forzado_por_prueba": forzado, "campeon_segun_corte": sensibilidad})


def calibrate(cfg, key):
    d = _dir(cfg, key)
    nombre = _leer(d / "get_best_model.json")["campeon"]
    oof = joblib.load(d / f"oof_{nombre}.joblib")
    cols = _leer(d / "validate_data.json")["columnas"]
    modelo = ModeloFugaCalibrado(joblib.load(d / f"modelo_{nombre}.joblib"),
                                 ajustar_calibrador(oof["z"], oof["y"]), cols)
    joblib.dump(modelo, d / "campeon_calibrado.joblib")


def backtesting(cfg, key):
    d = _dir(cfg, key)
    meses, cols = _datos(cfg, key)
    modelo = joblib.load(d / "campeon_calibrado.joblib")
    nombre = _leer(d / "get_best_model.json")["campeon"]
    ref = _leer(d / "train.json")[nombre]["performance"]["auc_test"]
    filas = []
    for mes in cfg["backtest_meses"]:
        df = meses[mes]
        y = df[TARGET].astype(int)
        p = modelo.predict_proba(df[cols])[:, 1]
        sin = obtener_scores(modelo.pipeline, df[cols])
        interes = interes_en_riesgo(df)
        auc = float(roc_auc_score(y, p))
        # Huella de las filas evaluadas este mes: D21 exige que champion y challenger coincidan.
        fila = {"mes": mes, "n": len(df), "cohorte_hash": huella_cohorte(df),
                "auc": auc, "decay_percent": calcular_decay(ref, auc),
                "tasa_real": float(y.mean()), "prob_media": float(p.mean()),
                "prob_media_sin_calibrar": float(sin.mean()) if hasattr(modelo.pipeline, "predict_proba") else None,
                **{f"captura_top_{int(f * 100)}": captura_interes(y, p * interes, interes, f)
                   for f in cfg["sensibilidad_top"]},
                "captura_solo_prob": captura_interes(y, p, interes, cfg["business_metric"]["top_fraction"]),
                "captura_solo_interes": captura_interes(y, interes, interes, cfg["business_metric"]["top_fraction"])}
        filas.append(fila)
    _escribir(d / "backtesting.json", {"auc_validacion": ref, "meses": filas})


# Alias que asigna el entrenamiento de fuga. Nunca es "champion": la promoción la hace el DAG de aprobación.
ALIAS_CANDIDATO = "challenger"


def register_champion(cfg, key):
    """Registra el modelo entrenado como candidato (alias challenger) sin promoverlo a champion."""
    d = _dir(cfg, key)
    nombre = _leer(d / "get_best_model.json")["campeon"]
    perf = _leer(d / "train.json")[nombre]["performance"]
    meta = cfg["cartera"]["modelos"]["fuga"]
    registro = meta["registry_name"] + ("-prueba" if cfg["modo_prueba"] else "")
    with _rastreo(cfg, "register_champion", key) as run:
        import mlflow.sklearn
        client = mlflow.MlflowClient()
        # No se lee ni se mueve el alias champion: la promoción se reserva a D21 + aprobación humana.
        try:
            previas = [v for v in client.search_model_versions(f"name='{registro}'")
                       if v.tags.get("run_key") == key]
        except mlflow.exceptions.MlflowException:
            previas = []
        if previas:
            version = max(previas, key=lambda v: int(v.version)).version
        else:
            mlflow.set_tag("algoritmo_campeon", nombre)
            mlflow.log_metrics({k: v for k, v in perf.items() if v is not None})
            for f in _leer(d / "backtesting.json")["meses"]:
                mlflow.log_metrics({f"backtest.{k}": v for k, v in f.items()
                                    if isinstance(v, float)}, step=int(f["mes"][1:]))
            info = mlflow.sklearn.log_model(joblib.load(d / "campeon_calibrado.joblib"), artifact_path="model",
                                            serialization_format="cloudpickle",
                                            pip_requirements=["scikit-learn", "pandas", "numpy", "xgboost",
                                                              "lightgbm", "catboost", "cloudpickle"])
            version = mlflow.register_model(info.model_uri, registro).version
            for k, v in {"run_key": key, "algoritmo": nombre, "codigo_fuga_hash": hash_codigo(),
                         "data_hash": _leer(d / "validate_data.json")["data_hash"]}.items():
                client.set_model_version_tag(registro, version, k, v)
            client.set_registered_model_alias(registro, ALIAS_CANDIDATO, version)
        run_id = run.info.run_id
    _escribir(d / "register_champion.json", {"registro": registro, "alias": ALIAS_CANDIDATO,
                                             "version": str(version), "run_id": run_id})


def generate_report(cfg, key):
    d = _dir(cfg, key)
    res, best = _leer(d / "train.json"), _leer(d / "get_best_model.json")
    bt, reg = _leer(d / "backtesting.json"), _leer(d / "register_champion.json")
    info = _leer(d / "validate_data.json")
    top = int(cfg["business_metric"]["top_fraction"] * 100)
    L = ["# Modelo de fuga (cancela_3m)", ""]
    if cfg["modo_prueba"]:
        L += ["**CORRIDA DE PRUEBA: estas métricas no se reportan.**", ""]
    L += [f"Campeón: **{best['campeon']}** | registro `{reg['registro']}` v{reg['version']} (@{reg.get('alias', ALIAS_CANDIDATO)}, pendiente de D21 y aprobación) | "
          f"{info['n_columnas']} variables | corrida `{key}`", "",
          "## Validación temporal (p4, p5, p6)", "",
          "Cortes con rezago de 3 meses: " + "; ".join(f"{', '.join(e)} → {v}" for e, v in cortes(cfg)) + ".", "",
          f"Métrica de negocio: interés en riesgo capturado en el top {top}% ordenando por "
          "probabilidad calibrada × interés.", "",
          f"| Modelo | AUC | Decay % | Interés capturado top {top}% | Pasa filtros | Campeón |",
          "|---|---|---|---|---|---|"]
    for n, r in sorted(res.items(), key=lambda x: -x[1]["performance"]["interest_capture_top_k"]):
        p = r["performance"]
        pasa = p["auc_test"] >= cfg["min_auc_test"] and p["decay_percent"] <= cfg["max_decay_percent"]
        L.append(f"| {n} | {p['auc_test']:.4f} | {p['decay_percent']:.2f} | {p['interest_capture_top_k']:.4f} | "
                 f"{'sí' if pasa else 'no'} | {'★' if n == best['campeon'] else ''} |")
    ref_p = res[best["campeon"]]["performance"]
    L += ["", f"Referencias con el campeón (top {top}%): ordenar solo por interés, sin modelo, "
          f"{ref_p['captura_solo_interes']:.4f}; solo por probabilidad, {ref_p['captura_solo_prob']:.4f}.",
          "", "Campeón según el corte (sensibilidad, no cambia la elección): "
          + ", ".join(f"{k}: {v}" for k, v in best["campeon_segun_corte"].items()), "",
          "## Backtesting del campeón calibrado (p7–p9)", "",
          "| Mes | n | AUC | Tasa real | Prob. media | Sin calibrar | Top 10% | Top 20% | Top 30% | "
          "Solo prob. 20% | Solo interés 20% |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in bt["meses"]:
        sc = "—" if f["prob_media_sin_calibrar"] is None else f"{f['prob_media_sin_calibrar']:.3f}"
        L.append(f"| {f['mes']} | {f['n']} | {f['auc']:.4f} | {f['tasa_real']:.3f} | {f['prob_media']:.3f} | {sc} | "
                 f"{f['captura_top_10']:.3f} | {f['captura_top_20']:.3f} | {f['captura_top_30']:.3f} | "
                 f"{f['captura_solo_prob']:.3f} | {f['captura_solo_interes']:.3f} |")
    L += ["", "## Limitaciones", "",
          "- `cancela_3m` madura 3 meses después. La validación respeta ese rezago. El modelo final usa "
          "p1–p6, que se conoce completo recién en p9: solo p9 es prueba limpia; p7 y p8 son de referencia.",
          "- La validación entrena con 1 a 3 meses, menos que el modelo final.",
          "- La validación con rezago se corrigió después de ver las corridas anteriores.",
          *(["- Las variables se eligieron con SHAP y se compararon en los mismos meses de validación "
             "(p4–p6): el resultado de validación puede ser optimista."] if cfg.get("variables") else []),
          "- El interés en riesgo es una aproximación (monto × TEA × plazo) para comparar modelos.",
          "- El corte de 20 % es un supuesto de capacidad de gestión.",
          "- La métrica se cambió (de ordenar por probabilidad a probabilidad × interés) después de ver "
          "la primera corrida, que capturaba menos que el azar.",
          "- El interés pesa mucho en esta métrica: comparar siempre contra ordenar solo por interés."]
    texto = "\n".join(L) + "\n"
    (d / "reporte.md").write_text(texto, encoding="utf-8")
    if not cfg["modo_prueba"]:
        out = ROOT / cfg["reporte_md"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(texto, encoding="utf-8")
        ref_path = ROOT / cfg["referencia_json"]
        ref = _leer(ref_path) if ref_path.is_file() else {}
        ref["fuga"] = {"auc": bt["auc_validacion"]}
        _escribir(ref_path, ref)
    with _rastreo(cfg, "generate_report", key):
        mlflow.log_artifact(str(d / "reporte.md"), "reporte")
    print(texto)


ETAPAS = ["validate_data", "prepare_data", "hpo_model", "select_hpo", "train", "get_best_model",
          "calibrate", "backtesting", "register_champion", "generate_report"]


def ejecutar(etapa, cfg, key=None, modelo=None):
    if etapa == "validate_data":
        key, data_hash = run_key(cfg)
        validate_data(cfg, key, data_hash)
        return key
    if etapa == "hpo_model":
        hpo_model(cfg, key, modelo)
    else:
        globals()[etapa](cfg, key)
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/fuga.yaml")
    ap.add_argument("--prueba", action="store_true", help="1 trial y 10 %% de datos; no toca el campeón real")
    ap.add_argument("--n-trials", type=int)
    ap.add_argument("--sample-fraction", type=float)
    a = ap.parse_args()
    cfg = cargar_config(a.config, a.n_trials or (1 if a.prueba else None),
                        a.sample_fraction or (0.1 if a.prueba else None))
    key = ejecutar("validate_data", cfg)
    ejecutar("prepare_data", cfg, key)
    for m in MODELOS:
        ejecutar("hpo_model", cfg, key, m)
    for etapa in ETAPAS[3:]:
        ejecutar(etapa, cfg, key)


if __name__ == "__main__":
    main()

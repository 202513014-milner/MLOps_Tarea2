"""El backtesting de fuga publica la huella de cohorte que exige D21."""
import ast
from pathlib import Path

import pandas as pd

from src.cartera.cohortes import huella_cohorte

PIPELINE_PATH = Path(__file__).resolve().parents[1] / "src" / "fuga" / "pipeline.py"


def _backtesting():
    tree = ast.parse(PIPELINE_PATH.read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "backtesting")


def test_backtesting_incluye_cohorte_hash_de_las_filas_evaluadas():
    fila = next(n for n in ast.walk(_backtesting()) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "fila" for t in n.targets))
    claves = {k.value: v for k, v in zip(fila.value.keys, fila.value.values) if isinstance(k, ast.Constant)}
    assert "cohorte_hash" in claves
    llamada = claves["cohorte_hash"]
    assert isinstance(llamada, ast.Call) and llamada.func.id == "huella_cohorte"
    # Se calcula sobre el mismo df que produce n y las predicciones del mes.
    assert isinstance(llamada.args[0], ast.Name) and llamada.args[0].id == "df"


def test_huella_es_valida_para_d21_con_columnas_de_fuga():
    df = pd.DataFrame({"key_value": [3, 1, 2], "partition": ["p9"] * 3, "cancela_3m": [0, 1, 0]})
    h = huella_cohorte(df)
    assert len(h) == 64 and all(c in "0123456789abcdef" for c in h)
    assert h == huella_cohorte(df.sample(frac=1, random_state=0))

"""Guarda estática para que el DAG de monto no pueda promover el champion."""
import ast
from pathlib import Path


DAG_PATH = Path(__file__).resolve().parents[1] / "dags" / "monto_training_dag.py"


def test_dag_monto_no_expone_promocion_directa():
    tree = ast.parse(DAG_PATH.read_text(encoding="utf-8"))
    dag_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DAG"
    )
    params = next(keyword.value for keyword in dag_call.keywords if keyword.arg == "params")
    assert isinstance(params, ast.Dict)
    assert not any(
        isinstance(key, ast.Constant) and key.value == "promote_champion"
        for key in params.keys
    )

    promotion_flag = next(
        value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "promote_champion"
    )
    assert isinstance(promotion_flag, ast.Constant) and promotion_flag.value is False

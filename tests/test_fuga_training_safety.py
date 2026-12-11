"""Guarda estática para que el entrenamiento de fuga no pueda promover el champion."""
import ast
from pathlib import Path

PIPELINE_PATH = Path(__file__).resolve().parents[1] / "src" / "fuga" / "pipeline.py"


def _arbol():
    return ast.parse(PIPELINE_PATH.read_text(encoding="utf-8"))


def _funcion(tree, nombre):
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == nombre)


def test_alias_candidato_no_es_champion():
    tree = _arbol()
    asignacion = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "ALIAS_CANDIDATO" for t in n.targets))
    assert isinstance(asignacion.value, ast.Constant)
    assert asignacion.value.value == "challenger"


def test_register_champion_solo_asigna_alias_candidato():
    fn = _funcion(_arbol(), "register_champion")
    llamadas = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == "set_registered_model_alias"]
    assert llamadas, "register_champion debe registrar el candidato con un alias"
    for llamada in llamadas:
        alias = llamada.args[1]
        assert isinstance(alias, ast.Name) and alias.id == "ALIAS_CANDIDATO", \
            "el entrenamiento de fuga no debe mover el alias champion ni usar meta['alias']"


def test_ningun_codigo_de_fuga_promueve_champion():
    texto = PIPELINE_PATH.read_text(encoding="utf-8")
    assert "transition_model_version_stage" not in texto
    fn_src = ast.get_source_segment(texto, _funcion(_arbol(), "register_champion"))
    assert 'meta["alias"]' not in fn_src

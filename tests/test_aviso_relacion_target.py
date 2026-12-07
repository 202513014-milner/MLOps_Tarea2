"""Aviso temprano de concept drift por relación variable-target (extra de la Persona 2)."""
from src.cartera.monitoreo import aviso_relacion_target


def _rep(mes, rojas, modelo="monto"):
    ind = [{"modelo": modelo, "indicador": "relacion_target", "segmento": v, "estado": "rojo", "tipo": "directo"}
           for v in rojas]
    ind.append({"modelo": modelo, "indicador": "relacion_target", "segmento": "otra", "estado": "verde",
                "tipo": "directo"})
    return {"mes": mes, "indicadores": ind}


def test_avisa_con_tres_variables_dos_meses_seguidos():
    r = [_rep("p9", ["a", "b", "c"]), _rep("p10", ["a", "b", "c", "d"])]
    assert aviso_relacion_target(r, "monto") == {"meses": 2, "variables": ["a", "b", "c", "d"]}


def test_no_avisa_con_dos_variables():
    assert aviso_relacion_target([_rep("p9", ["a", "b"]), _rep("p10", ["a", "b"])], "monto") is None


def test_no_avisa_si_solo_un_mes():
    assert aviso_relacion_target([_rep("p9", []), _rep("p10", ["a", "b", "c"])], "monto") is None


def test_no_avisa_con_meses_no_consecutivos():
    assert aviso_relacion_target([_rep("p8", ["a", "b", "c"]), _rep("p10", ["a", "b", "c"])], "monto") is None


def test_ignora_otros_modelos():
    r = [_rep("p9", ["a", "b", "c"], "fuga"), _rep("p10", ["a", "b", "c"], "fuga")]
    assert aviso_relacion_target(r, "monto") is None

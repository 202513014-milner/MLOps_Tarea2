import pandas as pd
import pytest

from src.cartera.comun.validacion import (
    validar_cohorte_exacta,
    validar_esquema_compatible,
    validar_meses_consecutivos,
    validar_particion,
)
from src.cartera.comun.datos import _unir, cargar_particion, meses_disponibles


def _extrac(**cambios):
    datos = {
        "key_value": ["cliente-a", "cliente-b"],
        "partition": ["p7", "p7"],
        "p_fecinformacion": [20250101, 20250101],
        "target": [0, 1],
        # El diccionario permite nulos en predictores; no deben rechazarse aquí.
        "sldvig_tcrsrcf": [None, 120.0],
    }
    datos.update(cambios)
    return pd.DataFrame(datos)


def test_extrac_valido_permite_nulos_en_predictores():
    reporte = validar_particion(_extrac(), "p7")
    assert reporte["llave_unica"] is True
    assert reporte["filas"] == 2


@pytest.mark.parametrize(
    ("cambios", "mensaje"),
    [
        ({"key_value": ["cliente-a", None]}, "key_value contiene nulos"),
        ({"key_value": ["cliente-a", "cliente-a"]}, "duplicada"),
        ({"partition": ["p7", "p8"]}, "partition debe ser p7"),
        ({"p_fecinformacion": ["20250102", "20250102"]}, "día 1"),
        ({"p_fecinformacion": ["fecha", "20250101"]}, "formato YYYYMMDD"),
        ({"p_fecinformacion": [20250101, 20250201]}, "único mes"),
        ({"target": [0, None]}, "target contiene nulos"),
        ({"target": [0, 2]}, "target debe ser binario"),
    ],
)
def test_extrac_rechaza_incumplimientos_del_diccionario(cambios, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        validar_particion(_extrac(**cambios), "p7")


def test_targets_extra_permite_nulos_por_rezago_pero_rechaza_clases_invalidas():
    df = pd.DataFrame(
        {"key_value": ["a", "b"], "partition": ["p10", "p10"], "cancela_3m": [None, 1]}
    )
    assert validar_particion(df, "p10", familia="targets_extra")["filas"] == 2
    df.loc[0, "cancela_3m"] = 2
    with pytest.raises(ValueError, match="cancela_3m debe ser binario"):
        validar_particion(df, "p10", familia="targets_extra")


def test_cohorte_exige_mismas_llaves_en_archivos_a_unir():
    base = _extrac()
    extra = pd.DataFrame(
        {"key_value": ["cliente-b", "cliente-a"], "partition": ["p7", "p7"], "x": [1, 2]}
    )
    validar_cohorte_exacta(base, extra, "p7_data_extra.csv")

    extra.loc[1, "key_value"] = "cliente-c"
    with pytest.raises(ValueError, match="cohorte distinta"):
        validar_cohorte_exacta(base, extra, "p7_data_extra.csv")


def test_union_rechaza_filas_extra_que_no_existen_en_base(tmp_path):
    base = pd.DataFrame({"key_value": ["a"], "partition": ["p7"], "x": [1]})
    extra = pd.DataFrame(
        {"key_value": ["a", "extra-only"], "partition": ["p7", "p7"], "y": [2, 3]}
    )
    ruta = tmp_path / "p7_data_extra.csv"
    extra.to_csv(ruta, index=False)

    with pytest.raises(ValueError, match="cohorte distinta"):
        _unir(base, ruta, ruta.name, "p7", "data_extra")


def test_cargar_particion_valida_extrac_antes_de_quitar_targets_en_inferencia(tmp_path):
    df = _extrac().drop(columns="target")
    df.to_csv(tmp_path / "p7_extrac.csv", index=False)

    salida = cargar_particion(tmp_path, "p7", con_targets=False, con_extra=False)

    assert "target" not in salida
    assert len(salida) == 2


def test_cargar_particion_rechaza_target_invalido_en_entrenamiento(tmp_path):
    _extrac(target=[0, 2]).to_csv(tmp_path / "p7_extrac.csv", index=False)

    with pytest.raises(ValueError, match="target debe ser binario"):
        cargar_particion(tmp_path, "p7", con_extra=False)


def test_cargar_particion_valida_archivo_extra(tmp_path):
    _extrac().to_csv(tmp_path / "p7_extrac.csv", index=False)
    pd.DataFrame(
        {"key_value": ["cliente-a", "cliente-b"], "partition": ["p7", "p8"], "x": [1, 2]}
    ).to_csv(tmp_path / "p7_data_extra.csv", index=False)

    with pytest.raises(ValueError, match="partition debe ser p7"):
        cargar_particion(tmp_path, "p7")


def test_meses_disponibles_rechaza_huecos(tmp_path):
    _extrac().to_csv(tmp_path / "p7_extrac.csv", index=False)
    _extrac(partition=["p9", "p9"]).to_csv(tmp_path / "p9_extrac.csv", index=False)

    with pytest.raises(ValueError, match="meses faltantes"):
        meses_disponibles(tmp_path)


def test_meses_disponibles_rechaza_esquema_mensual_incompatible(tmp_path):
    _extrac().to_csv(tmp_path / "p7_extrac.csv", index=False)
    _extrac().drop(columns="sldvig_tcrsrcf").to_csv(tmp_path / "p8_extrac.csv", index=False)

    with pytest.raises(ValueError, match="esquema distinto a p7"):
        meses_disponibles(tmp_path)


def test_meses_consecutivos_rechaza_huecos_orden_incorrecto_y_duplicados():
    validar_meses_consecutivos(["p7", "p8", "p9"])
    with pytest.raises(ValueError, match="meses faltantes"):
        validar_meses_consecutivos(["p7", "p9"])
    with pytest.raises(ValueError, match="ordenados y no repetirse"):
        validar_meses_consecutivos(["p8", "p7"])
    with pytest.raises(ValueError, match="ordenados y no repetirse"):
        validar_meses_consecutivos(["p7", "p7"])


def test_esquema_compara_columnas_dentro_de_la_misma_familia():
    referencia = _extrac()
    validar_esquema_compatible({"p7": referencia, "p8": referencia.copy()})

    diferente = referencia.drop(columns="sldvig_tcrsrcf")
    with pytest.raises(ValueError, match="esquema distinto a p7"):
        validar_esquema_compatible({"p7": referencia, "p8": diferente})

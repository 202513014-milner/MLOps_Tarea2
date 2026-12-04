"""Pruebas unitarias de contratos del modelo de monto (pytest)."""
import pandas as pd
import pytest
from src.monto.data import seleccionar_features, preparar_cohorte
from src.monto.evaluation import GetBestModel, limitar_prediccion


def test_limite_de_oferta():
    assert limitar_prediccion([-10, 50, 130], [100, 80, 120]).tolist()==[0,50,120]


def test_limite_rechaza_oferta_invalida():
    with pytest.raises(ValueError): limitar_prediccion([4], [float("nan")])


def test_selector_mae_y_desempate_total():
    a={"model_name":"a","mae_mean_soles":10,"abs_total_error_mean_soles":20}
    b={"model_name":"b","mae_mean_soles":10,"abs_total_error_mean_soles":5}
    assert GetBestModel([a,b])["model_name"]=="b"


def test_targets_y_metadatos_no_entran_en_features():
    df=pd.DataFrame(columns=["monto","ingreso","target","monto_aceptado","copamiento","key_value","_periodo"])
    features=seleccionar_features(df,{"offer_column":"monto"})
    assert features==["monto","ingreso"]


def test_cohorte_omite_no_compradores_y_monto_cero():
    df=pd.DataFrame({"target":[1,0,1],"monto_aceptado":[100,0,0]})
    out=preparar_cohorte(df,1)
    assert len(out)==1 and out.iloc[0]["monto_aceptado"]==100

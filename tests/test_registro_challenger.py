from types import SimpleNamespace

from src.cartera.registro_challenger import registrar_challenger


class ClienteMLflowSimulado:
    def __init__(self):
        self.aliases = {"champion": "1"}
        self.versiones = {
            "1": SimpleNamespace(run_id="run_champion"),
            "2": SimpleNamespace(run_id="run_challenger"),
        }

    def get_model_version(self, nombre, version):
        return self.versiones[str(version)]

    def get_registered_model(self, nombre):
        return SimpleNamespace(aliases=self.aliases.copy())

    def set_registered_model_alias(self, nombre, alias, version):
        self.aliases[alias] = str(version)


def test_registrar_challenger_no_modifica_champion():
    cliente = ClienteMLflowSimulado()

    resultado = registrar_challenger(
        cliente,
        "cartera-fuga-prueba",
        "2",
    )

    assert cliente.aliases["champion"] == "1"
    assert cliente.aliases["challenger"] == "2"
    assert resultado["alias_champion_modificado"] is False
    assert resultado["decision"] == "pendiente_evaluacion_d21"

def test_no_permite_champion_como_challenger():
    import pytest

    cliente = ClienteMLflowSimulado()

    with pytest.raises(ValueError, match="ya es champion"):
        registrar_challenger(
            cliente,
            "cartera-fuga-prueba",
            "1",
        )

    assert cliente.aliases == {"champion": "1"}


def test_no_permite_version_inexistente():
    import pytest

    cliente = ClienteMLflowSimulado()

    with pytest.raises(KeyError):
        registrar_challenger(
            cliente,
            "cartera-fuga-prueba",
            "99",
        )

    assert cliente.aliases == {"champion": "1"}

from src.cartera.registro_challenger import promover_challenger


def test_no_promueve_si_d21_rechaza():
    import pytest

    cliente = ClienteMLflowSimulado()
    cliente.aliases["challenger"] = "2"

    decision_d21 = {
        "criterios_cumplidos": False,
        "decision": "rechazado",
        "champion_version": "1",
        "champion_run_id": "run_champion",
        "challenger_version": "2",
        "challenger_run_id": "run_challenger",
    }

    with pytest.raises(ValueError, match="D21 no cumple"):
        promover_challenger(
            cliente,
            "cartera-fuga-prueba",
            decision_d21,
            aprobado_por="Responsable de aprobación",
        )

    assert cliente.aliases["champion"] == "1"
    assert cliente.aliases["challenger"] == "2"

def test_no_promueve_sin_aprobacion_humana():
    import pytest

    cliente = ClienteMLflowSimulado()
    cliente.aliases["challenger"] = "2"

    decision_d21 = {
        "criterios_cumplidos": True,
        "decision": "pendiente_aprobacion",
        "champion_version": "1",
        "champion_run_id": "run_champion",
        "challenger_version": "2",
        "challenger_run_id": "run_challenger",
    }

    with pytest.raises(ValueError, match="aprobación humana"):
        promover_challenger(
            cliente,
            "cartera-fuga-prueba",
            decision_d21,
            aprobado_por="",
        )

    assert cliente.aliases["champion"] == "1"
    assert cliente.aliases["challenger"] == "2"

def test_promocion_autorizada_conserva_champion_anterior():
    cliente = ClienteMLflowSimulado()
    cliente.aliases["challenger"] = "2"

    # Simular el almacenamiento de etiquetas en MLflow.
    cliente.tags = {}

    def guardar_tag(nombre, version, clave, valor):
        cliente.tags[(nombre, str(version), clave)] = valor

    cliente.set_model_version_tag = guardar_tag

    decision_d21 = {
        "criterios_cumplidos": True,
        "decision": "pendiente_aprobacion",
        "champion_version": "1",
        "champion_run_id": "run_champion",
        "challenger_version": "2",
        "challenger_run_id": "run_challenger",
    }

    resultado = promover_challenger(
        cliente,
        "cartera-fuga-prueba",
        decision_d21,
        aprobado_por="Responsable autorizado",
        verificador_autorizacion=lambda modelo, decision, responsable: True,
    )

    assert cliente.aliases["champion"] == "2"
    assert resultado["champion_anterior"] == "1"
    assert resultado["champion_nuevo"] == "2"
    assert resultado["decision"] == "promovido"

    assert cliente.tags[
        ("cartera-fuga-prueba", "2", "previous_champion_version")
    ] == "1"

    assert cliente.tags[
        ("cartera-fuga-prueba", "2", "approved_by")
    ] == "Responsable autorizado"

from src.cartera.registro_challenger import rollback_champion


def test_promocion_y_rollback_restauran_champion():
    cliente = ClienteMLflowSimulado()
    cliente.aliases["challenger"] = "2"
    cliente.tags = {}

    def guardar_tag(nombre, version, clave, valor):
        cliente.tags[(nombre, str(version), clave)] = valor
        cliente.versiones[str(version)].tags = {
            **getattr(cliente.versiones[str(version)], "tags", {}),
            clave: valor,
        }

    cliente.set_model_version_tag = guardar_tag

    decision_d21 = {
        "criterios_cumplidos": True,
        "decision": "pendiente_aprobacion",
        "champion_version": "1",
        "champion_run_id": "run_champion",
        "challenger_version": "2",
        "challenger_run_id": "run_challenger",
    }

    promocion = promover_challenger(
        cliente,
        "cartera-fuga-prueba",
        decision_d21,
        aprobado_por="Responsable autorizado",
        verificador_autorizacion=lambda modelo, decision, responsable: True,
    )

    assert promocion["decision"] == "promovido"
    assert cliente.aliases["champion"] == "2"

    reversion = rollback_champion(
        cliente,
        "cartera-fuga-prueba",
        autorizado_por="Responsable autorizado",
    )

    assert reversion["decision"] == "rollback_ejecutado"
    assert reversion["version_revertida"] == "2"
    assert reversion["champion_restaurado"] == "1"
    assert cliente.aliases["champion"] == "1"
    assert cliente.tags[
        ("cartera-fuga-prueba", "2", "rollback_authorized_by")
    ] == "Responsable autorizado"

def test_no_promueve_solo_con_nombre_de_aprobador():
    import pytest

    cliente = ClienteMLflowSimulado()
    cliente.aliases["challenger"] = "2"
    cliente.set_model_version_tag = lambda *args: None

    decision_d21 = {
        "criterios_cumplidos": True,
        "decision": "pendiente_aprobacion",
        "champion_version": "1",
        "champion_run_id": "run_champion",
        "challenger_version": "2",
        "challenger_run_id": "run_challenger",
    }

    with pytest.raises(ValueError, match="autorización verificable"):
        promover_challenger(
            cliente,
            "cartera-fuga-prueba",
            decision_d21,
            aprobado_por="Nombre escrito sin verificar",
        )

    assert cliente.aliases["champion"] == "1"


def test_no_promueve_si_verificador_rechaza():
    import pytest

    cliente = ClienteMLflowSimulado()
    cliente.aliases["challenger"] = "2"
    cliente.set_model_version_tag = lambda *args: None

    decision_d21 = {
        "criterios_cumplidos": True,
        "decision": "pendiente_aprobacion",
        "champion_version": "1",
        "champion_run_id": "run_champion",
        "challenger_version": "2",
        "challenger_run_id": "run_challenger",
    }

    with pytest.raises(ValueError, match="autorización verificable"):
        promover_challenger(
            cliente,
            "cartera-fuga-prueba",
            decision_d21,
            aprobado_por="Responsable autorizado",
            verificador_autorizacion=lambda modelo, decision, responsable: False,
        )

    assert cliente.aliases["champion"] == "1"
    assert cliente.aliases["challenger"] == "2"

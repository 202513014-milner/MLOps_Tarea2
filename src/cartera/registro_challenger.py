"""Registro seguro de challengers para el Proyecto Final MLOps."""


def registrar_challenger(client, nombre_modelo, version):
    """Asigna el alias challenger sin modificar el champion."""

    version = str(version)

    # Verificar que la versión realmente existe.
    candidato = client.get_model_version(nombre_modelo, version)

    # Consultar el champion vigente.
    modelo = client.get_registered_model(nombre_modelo)
    champion_antes = modelo.aliases.get("champion")

    if champion_antes == version:
        raise ValueError(
            "La versión candidata ya es champion."
        )

    # Registrar únicamente el alias challenger.
    client.set_registered_model_alias(
        nombre_modelo, "challenger", version
    )

    # Comprobar que champion no cambió.
    modelo_despues = client.get_registered_model(nombre_modelo)
    champion_despues = modelo_despues.aliases.get("champion")

    if champion_antes != champion_despues:
        raise RuntimeError(
            "El alias champion cambió inesperadamente."
        )

    return {
        "modelo": nombre_modelo,
        "challenger_version": version,
        "challenger_run_id": candidato.run_id,
        "champion_version": champion_despues,
        "alias_champion_modificado": False,
        "decision": "pendiente_evaluacion_d21",
    }


def promover_challenger(client, nombre_modelo, decision_d21, aprobado_por, verificador_autorizacion=None):
    """Promueve únicamente con D21 favorable y aprobación humana explícita."""

    if decision_d21.get("criterios_cumplidos") is not True:
        raise ValueError("D21 no cumple los criterios de aceptación.")

    if decision_d21.get("decision") != "pendiente_aprobacion":
        raise ValueError("La decisión D21 no está pendiente de aprobación.")

    if not isinstance(aprobado_por, str) or not aprobado_por.strip():
        raise ValueError("Se requiere aprobación humana identificable.")

    if not callable(verificador_autorizacion):
        raise ValueError("Se requiere autorización verificable antes de promover el challenger.")

    autorizado = verificador_autorizacion(
        nombre_modelo, decision_d21, aprobado_por.strip()
    )
    if autorizado is not True:
        raise ValueError("Se requiere autorización verificable antes de promover el challenger.")

    registrado = client.get_registered_model(nombre_modelo)
    champion_actual = registrado.aliases.get("champion")
    challenger_actual = registrado.aliases.get("challenger")

    if not champion_actual or not challenger_actual:
        raise ValueError("Se requieren champion y challenger registrados.")

    if str(champion_actual) != str(decision_d21["champion_version"]):
        raise ValueError("La versión champion no coincide con D21.")

    if str(challenger_actual) != str(decision_d21["challenger_version"]):
        raise ValueError("La versión challenger no coincide con D21.")

    champion = client.get_model_version(nombre_modelo, str(champion_actual))
    challenger = client.get_model_version(nombre_modelo, str(challenger_actual))

    if champion.run_id != decision_d21["champion_run_id"]:
        raise ValueError("El run_id del champion no coincide con D21.")

    if challenger.run_id != decision_d21["challenger_run_id"]:
        raise ValueError("El run_id del challenger no coincide con D21.")

    # Conservar la versión vigente como referencia para rollback.
    client.set_model_version_tag(
        nombre_modelo,
        str(challenger_actual),
        "previous_champion_version",
        str(champion_actual),
    )

    client.set_model_version_tag(
        nombre_modelo,
        str(challenger_actual),
        "approved_by",
        aprobado_por.strip(),
    )

    # Único punto donde se modifica el alias champion.
    client.set_registered_model_alias(
        nombre_modelo, "champion", str(challenger_actual)
    )

    return {
        "modelo": nombre_modelo,
        "champion_anterior": str(champion_actual),
        "champion_nuevo": str(challenger_actual),
        "aprobado_por": aprobado_por.strip(),
        "decision": "promovido",
    }


def rollback_champion(client, nombre_modelo, autorizado_por):
    """Restaura el champion anterior con autorización explícita."""

    if not isinstance(autorizado_por, str) or not autorizado_por.strip():
        raise ValueError("Se requiere autorización humana para rollback.")

    registrado = client.get_registered_model(nombre_modelo)
    version_actual = registrado.aliases.get("champion")

    if not version_actual:
        raise ValueError("No existe un champion registrado.")

    actual = client.get_model_version(nombre_modelo, str(version_actual))
    version_anterior = actual.tags.get("previous_champion_version")

    if not version_anterior:
        raise ValueError("No existe una versión anterior para rollback.")

    if str(version_anterior) == str(version_actual):
        raise ValueError("La versión anterior coincide con el champion actual.")

    # Comprobar que la versión anterior existe antes de modificar el alias.
    client.get_model_version(nombre_modelo, str(version_anterior))

    # Restaurar el champion anterior.
    client.set_registered_model_alias(
        nombre_modelo, "champion", str(version_anterior)
    )

    # Registrar la operación.
    client.set_model_version_tag(
        nombre_modelo,
        str(version_actual),
        "rollback_authorized_by",
        autorizado_por.strip(),
    )

    return {
        "modelo": nombre_modelo,
        "version_revertida": str(version_actual),
        "champion_restaurado": str(version_anterior),
        "autorizado_por": autorizado_por.strip(),
        "decision": "rollback_ejecutado",
    }

# Contrato de integración v1 — Proyecto Final MLOps

Estado: ACORDADO POR EL EQUIPO (versión de entrega). Las limitaciones están en las secciones 5.3, 7 y 9.

## 1. Objetivo

Establecer los contratos de intercambio entre inferencia,
monitoreo, D20, D21, alertas tempranas y aprobación humana.

Se reutilizarán las estructuras y validadores existentes.
Este documento no implica que todas las integraciones estén
implementadas.

## 2. C2 — Scores de cartera (existente)

Fuente: src/cartera/comun/contratos.py
Validador: validar_scores()

Columnas obligatorias:
- key_value: identificador del registro.
- partition: periodo de evaluación, por ejemplo p8.
- p_toma: probabilidad de toma, entre 0 y 1.
- monto_estimado: monto estimado, no negativo.
- p_cancela: probabilidad de cancelación, entre 0 y 1.
- ganancia_esperada: p_toma * monto_estimado * (1 - p_cancela).
- grupo_ejec: grupo de ejecución entre 1 y 10.

No se permiten nulos ni duplicados por key_value y partition.

Archivo operativo existente:
<dir_salida>/<periodo>/scores_cartera.csv

El archivo scores_mock.csv, si se utiliza, deberá respetar
C2 y no introducir una estructura incompatible.

## 3. C3 — Monitoreo (existente)

Fuente: src/cartera/comun/contratos.py
Validador: validar_monitoreo()

Estructura mínima:
- mes
- indicadores
- migracion
- grupos

Campos obligatorios por indicador:
modelo, nivel, indicador, segmento, valor, referencia,
estado, tipo y accion.

Estados permitidos: verde, ambar, rojo y sin_dato.

Convención propuesta:
reports/data/monitoreo_<periodo>.json

Periodo actual: pN, por ejemplo p8.

El tablero debe consumir únicamente monitoreo_*.json.

## 4. D20 — Gatillo del challenger (implementado)

Entrada: reporte C3 del periodo.

Salida:
reports/data/decision_d20_<periodo>.json

Estructura:
- mes
- resultados por modelo

Cada resultado incluye:
modelo, mes, gatillo_activado, target_maduro,
indicadores_rojos, motivo, decision y estado_ejecucion.

Decisiones:
- entrenar_challenger
- mantener_seguimiento

D20 decide si corresponde preparar un challenger.
No ejecuta entrenamiento ni modifica el champion.

## 5. D21 - Comparación técnica

Fuentes:
- src/cartera/comparar_challenger.py
- src/cartera/cohortes.py

Entrada:
- modelo
- champion: version, run_id y periodos
- challenger: version, run_id y periodos
- cfg: políticas de aceptación

Cada periodo debe contener:
- mes
- n
- cohorte_hash
- evaluacion_oot
- target_maduro
- métricas aplicables según el modelo

### 5.1 Validaciones implementadas

D21 exige los mismos periodos OOT, cantidades de
observaciones equivalentes, target maduro y huellas
SHA-256 idénticas entre champion y challenger.

La función huella_cohorte() calcula una huella
reproducible utilizando partition y key_value.

La normalización de identificadores numéricos
está integrada (PR #24):
- 101 y 101.0 representan el mismo identificador.
- Los identificadores de texto conservan sus ceros iniciales.
- Se rechazan identificadores numéricos no enteros.
- Se rechazan duplicados después de normalizar.

### 5.2 Regla para generar cohorte_hash

La huella se calcula sobre las filas efectivamente
evaluadas, después de aplicar los filtros del modelo.

Champion y challenger deben evaluarse sobre la misma
cohorte por periodo OOT.

La generación debe emplear el mismo procedimiento
de normalización, ordenamiento y cálculo SHA-256.

Los identificadores deben conservarse desde su origen.
Si la lectura de CSV elimina ceros iniciales, la huella
no puede recuperarlos posteriormente.

La coincidencia entre huellas proporcionadas no demuestra
por sí sola su procedencia. Esta debe vincularse con los
registros reales de evaluación.

### 5.3 Estado de integración por modelo

- Fuga (integrado): el backtesting publica `cohorte_hash` por mes,
  calculado sobre las filas evaluadas (PR #25), y
  `scripts/entrada_d21_fuga.py` arma la entrada de D21 desde una
  corrida (PR #28). El champion vigente (v4, corrida
  `fuga-af878e39e1f7cde1`) ya tiene su entrada con p7–p9.
  Política: `mejora_minima_negocio = 0.01` absoluto sobre
  `captura_interes` (top 20 %), en cada periodo (PR #29).
- Monto (limitación): `backtesting_p7_p12.csv` tiene métricas
  agregadas, pero no las llaves para calcular `cohorte_hash` y solo
  evalúa al candidato. Falta evaluar champion y challenger sobre los
  mismos compradores y periodos.
- Propensión (limitación): falta puntuar ambas versiones sobre la
  misma cohorte etiquetada, con `n` y `cohorte_hash`.

D21 está integrado de extremo a extremo solo para fuga. Monto y
propensión quedan documentados como mejora futura.

### 5.4 Salida de D21

Salida existente:
modelo, periodos_oot, champion_version, champion_run_id,
challenger_version, challenger_run_id, criterios_cumplidos,
decision, estado_aprobacion, alias_champion_modificado,
motivo, evidencias y metadatos.

Decisiones:
- rechazado
- pendiente_aprobacion

Persistencia propuesta:
reports/data/decision_d21_<periodo>.json

La escritura automática de esta salida todavía
requiere integración.

D21 no modifica directamente el alias champion de MLflow.

## 6. C4 — Alertas tempranas (implementado)

Fuente: `src/cartera/alertas.py`. Validador: `validar_alertas()` en
`src/cartera/comun/contratos.py`. Responsable: Kimberly (PR #20, #23).

Se derivan de C3 sin recalcular indicadores: toda alerta es un
indicador de `monitoreo_<periodo>.json` en ámbar o rojo, incluidas
las alertas `preventiva`. `monitorear_mes` las genera al terminar.

Archivo: `reports/data/alertas_tempranas_<periodo>.json`. El tablero
no lo lee (solo `monitoreo_*.json`).

Documento: `periodo`, `fuente` (monitoreo de origen), `simulado`,
`n_alertas`, `resumen` (conteo por severidad) y `alertas`.

Cada alerta: `periodo`, `modelo`, `nivel`, `indicador`, `segmento`,
`tipo`, `valor_observado`, `referencia`, `umbral_aplicado`,
`severidad` (`alta` si rojo, `media` si ámbar), `motivo`,
`accion_recomendada` y `fuente_config`
(`config/config.yaml#cartera_monitoreo`).

## 7. Aprobación humana (control implementado, flujo pendiente)

Estado: `promover_challenger()` en `src/cartera/registro_challenger.py`
solo promueve con D21 en `pendiente_aprobacion`, un aprobador
identificable y un `verificador_autorizacion` que devuelva `True`;
`rollback_champion()` permite volver a la versión anterior. No existe
todavía un verificador de autorización real ni un DAG que lo invoque,
por lo que **la promoción permanece bloqueada**. Ningún pipeline de
entrenamiento mueve el alias champion (monto: c98d35f; fuga: PR #22).
Esta parte queda documentada como limitación.

La aceptación técnica D21 no constituye autorización
para modificar el alias champion.

Flujo propuesto:
1. D21 produce pendiente_aprobacion.
2. Una persona autorizada revisa las evidencias.
3. Se registra una autorización verificable.
4. El DAG verifica autorización, modelo y versiones.
5. Se cambia el alias champion únicamente si corresponde.
6. Se conserva la versión anterior para rollback.

Datos mínimos propuestos:
- identificador de la decisión D21
- modelo
- champion_version y champion_run_id
- challenger_version y challenger_run_id
- identidad autenticada del aprobador
- decisión humana
- fecha de aprobación
- justificación
- referencia verificable de autorización

Un nombre escrito manualmente no constituye
una autorización suficiente.

La promoción debe permanecer bloqueada hasta implementar
un mecanismo de verificación confiable.

### Por qué el tablero no tiene botón de aprobación

Es una decisión de diseño. El tablero es de consulta y no incluye
un botón para promover modelos: no hay un verificador de
autorización ni un DAG de aprobación, y un botón sin esos controles
no permitiría comprobar quién aprueba y aparentaría un control que
no existe. Como siguiente paso se propone implementar la
autorización verificable y el DAG de aprobación, y recién entonces
evaluar un botón.

## 8. Responsabilidades propuestas

Persona 1 — Rosabel:
D20, D21, decisiones técnicas y políticas de aceptación.

Persona 2 — Kimberly:
Monitoreo, tablero y protección del pipeline de fuga.

Persona 3 — Milner:
CI, validación de datos, documentación y protección
del pipeline de monto.

Asignadas durante la integración:
- Datos simulados de scores: `simulados.py` (`scores_<mes>.csv`, validados con C2);
  no se crea un `scores_mock.csv` aparte.
- Alertas tempranas (C4), `cohorte_hash` y entrada D21 de fuga: Kimberly.
- Prueba integral y documentación final: los tres.

Fuera de alcance (limitaciones documentadas):
- DAG de aprobación con autorización verificable.
- Botón de aprobación en el tablero (ver sección 7).
- Entradas D21 de monto y propensión.

## 9. Criterios de aceptación de integración

### Controles existentes o probados individualmente

- C2 dispone de validar_scores().
- C3 dispone de validar_monitoreo().
- D20 genera decisiones sin entrenar ni modificar modelos.
- D21 valida periodos OOT, target maduro y cantidades equivalentes.
- D21 no modifica el alias champion.
- Las pruebas unitarias de Persona 1 están aprobadas.
- El PR #18 pasó las comprobaciones de CI en su rama actual.

### Controles cerrados en la integración

- El tablero ignora `decision_d20_*.json` (PR #19).
- D21 verifica la misma cohorte con `cohorte_hash` (SHA-256), no
  solo la misma cantidad (PR #24 y normalización de `key_value`).
- Los pipelines de monto y fuga no promueven el alias champion
  (c98d35f, PR #22).

### Validación final cerrada

- PR #26 integró validaciones de calidad y PR #33 incorporó validaciones multimensuales.
- El CI de `integration/proyecto-final` aprobó pruebas, build de Docker y carga de DAGs (run `48741850986`).
- La integración se fusionó en `main` mediante el PR #32; el equipo reportó también el CI de `main` y el despliegue de Pages aprobados.

### Limitaciones (fuera de alcance de la entrega)

- Autorización humana auténtica y DAG de aprobación: no
  implementados; la promoción queda bloqueada.
- Entradas D21 de monto y propensión (ver 5.3).

Estas limitaciones quedan documentadas como fuera del alcance de la entrega y no deben describirse como funcionalidades operativas.

## 10. Acuerdos tomados

- Rutas y campos: validados contra los módulos actuales (secciones 2–6).
- Scores simulados: se usan los de `simulados.py`, que cumplen C2.
- Alertas tempranas: formato C4 (sección 6), responsable Kimberly.
- Identidad de cohortes en D21: `cohorte_hash` SHA-256 con `key_value` normalizado.
- Política de fuga: `mejora_minima_negocio = 0.01` absoluto sobre
  `captura_interes` (top 20 %), en cada periodo OOT.
- Autorización humana y DAG de aprobación: fuera de alcance. El
  tablero no incluye botón de aprobación; la promoción permanece
  bloqueada (sección 7).
- Alcance de D21: integrado para fuga; monto y propensión como limitación.

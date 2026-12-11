# Contrato de integración v1 — Proyecto Final MLOps

Estado: PROPUESTA PARA REVISIÓN DEL EQUIPO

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
se desarrolla en feat/pf-d21-normalizacion:
- 101 y 101.0 representan el mismo identificador.
- Los identificadores de texto conservan sus ceros iniciales.
- Se rechazan identificadores numéricos no enteros.
- Se rechazan duplicados después de normalizar.

Esta normalización requiere integración mediante PR.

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

### 5.3 Integración pendiente por modelo

- Fuga: Kimberly incorporará cohorte_hash al
  backtesting real.
- Monto: coordinar con Milner la generación de
  cohorte_hash sobre los compradores efectivamente evaluados.
- Propensión: responsable de integración por confirmar.

Hasta completar estas conexiones, D21 no dispone de
evidencia de cohorte generada automáticamente para
todos los modelos.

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

## 6. Alertas tempranas (propuesta)

Antes de crear un contrato independiente se revisarán
los indicadores existentes de C3.

Campos propuestos para una alerta:
- modelo
- periodo o fecha_corte
- indicador
- valor_observado
- umbral_aplicado
- severidad
- motivo
- accion_recomendada
- fuente_config

Archivo propuesto: alertas_tempranas.json

Pendiente: definir responsable, ruta, agrupación del JSON
y relación con los indicadores del monitoreo.

## 7. Aprobación humana (propuesta)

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

## 8. Responsabilidades propuestas

Persona 1 — Rosabel:
D20, D21, decisiones técnicas y políticas de aceptación.

Persona 2 — Kimberly:
Monitoreo, tablero y protección del pipeline de fuga.

Persona 3 — Milner:
CI, validación de datos, documentación y protección
del pipeline de monto.

Responsabilidades por confirmar:
- Producción de scores_mock.csv.
- Generación de alertas_tempranas.json.
- Implementación del DAG de aprobación.
- Conexión del botón del tablero con el flujo de aprobación.
- Prueba integral y documentación final.

## 9. Criterios de aceptación de integración

### Controles existentes o probados individualmente

- C2 dispone de validar_scores().
- C3 dispone de validar_monitoreo().
- D20 genera decisiones sin entrenar ni modificar modelos.
- D21 valida periodos OOT, target maduro y cantidades equivalentes.
- D21 no modifica el alias champion.
- Las pruebas unitarias de Persona 1 están aprobadas.
- El PR #18 pasó las comprobaciones de CI en su rama actual.

### Controles pendientes de integración grupal

- Confirmar que el tablero ignore decision_d20_*.json.
- Verificar que champion y challenger usen exactamente
  la misma cohorte, no solo la misma cantidad de registros.
- Confirmar que los pipelines de monto y fuga no puedan
  promocionar directamente el alias champion.
- Implementar y verificar una autorización humana auténtica.
- Integrar el DAG de aprobación y el mecanismo de rollback.
- Ejecutar pruebas conjuntas en integration/proyecto-final.
- Confirmar pruebas, Docker y carga de DAGs en la rama integrada.

Estos pendientes son criterios para cerrar la integración;
no deben presentarse como funcionalidades ya operativas.

## 10. Acuerdos pendientes de la reunión

- Validar las rutas y campos con los módulos actuales.
- Confirmar el esquema de scores_mock.csv.
- Definir formato y responsable de alertas tempranas.
- Acordar la verificación de identidad de cohortes D21.
- Definir el mecanismo de autorización humana.
- Asignar la conexión del botón con el DAG.
- Establecer el orden de integración de los PR.
# Proyecto Final MLOps — Persona 1: D20 y D21

## 1. Alcance

Se implementaron las políticas de activación y comparación de
challengers para los modelos de propensión, monto y fuga.

Archivos principales:
- src/cartera/politicas_challenger.py
- src/cartera/comparar_challenger.py
- src/cartera/registro_challenger.py

## 2. D20 — Activación del challenger

D20 evalúa el reporte mensual de monitoreo.

El gatillo se activa si:
- El indicador principal del modelo está en rojo; o
- Existen dos indicadores directos distintos en rojo.

Se requiere target maduro. Las señales preventivas por sí
solas no activan el entrenamiento.

La decisión no ejecuta entrenamiento ni reemplaza modelos.

### Evidencia P8

- Propensión: gatillo activado.
- Indicadores: calibracion y relacion_target.
- Monto: mantener seguimiento.
- Fuga: mantener seguimiento.

La tarea evaluar_gatillo_d20 se incorporó al DAG
cartera_monitoring_pipeline entre monitorear_cartera
y generar_tablero.

La evidencia se guarda como decision_d20_<mes>.json.

## 3. D21 — Comparación champion/challenger

D21 recibe métricas OOT de ambos modelos y devuelve una
decisión técnica sin modificar alias en MLflow.

Propensión:
- Mejora AUC estrictamente superior a 0.005.
- Al menos dos períodos OOT comparables.
- Ratio O/E del challenger entre 0.8 y 1.2.

Monto:
- Reducción del MAE ponderado de al menos 1 %.
- Evaluación sobre períodos y poblaciones comparables.

Fuga:
- Exige target maduro y la misma cohorte en cada periodo OOT (`n` y `cohorte_hash`).
- `captura_interes` del top 20 % del challenger debe superar al champion por al menos `0.01` absoluto (un punto porcentual).
- El AUC del challenger debe ser igual o superior al del champion.
- El O/E del challenger debe estar entre `0.8` y `1.2`.

Una evaluación favorable devuelve pendiente_aprobacion.
Una evaluación desfavorable devuelve rechazado.

## 4. Registro y rollback

Se implementaron funciones para:
- Registrar una versión como challenger.
- Validar versiones y Run IDs antes de promover.
- Conservar la referencia al champion anterior.
- Restaurar el champion anterior mediante rollback.

La promoción exige un verificador de autorización.
Las pruebas utilizan verificadores simulados.

No existe todavía integración con una fuente confiable
de identidad y aprobación humana.

## 5. Validaciones

- 22 pruebas unitarias aprobadas.
- D20 probado con el reporte P8 existente.
- Sintaxis del DAG validada.
- GitHub Actions: pruebas y validación Docker/DAGs aprobadas
  en el PR #18.

## 6. Limitaciones y pendientes

- D21 está integrado de extremo a extremo para fuga. `scripts/entrada_d21_fuga.py` prepara la entrada del champion y la comparación verifica las cohortes mediante `n` y `cohorte_hash`.
- Monto y propensión siguen como limitaciones: falta generar entradas para evaluar champion y challenger de forma pareada sobre la misma cohorte y los mismos periodos.
- La autorización humana autenticada y el DAG de aprobación no están implementados. Por eso la promoción de `champion` permanece bloqueada.
- El flujo que parte de D20 y orquesta automáticamente el reentrenamiento del challenger no está implementado.

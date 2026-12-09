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
- Exige target maduro.
- La política de mejora mínima de negocio sigue pendiente
  de definición en la configuración actual.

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

- Falta integrar D21 con versiones reales y métricas OOT
  generadas sobre las mismas cohortes verificadas por ID.
- Falta implementar una aprobación humana autenticada.
- El modelo oficial automl-venta-financiera no fue encontrado
  en el servidor MLflow local consultado.
- Los DAGs originales de entrenamiento pueden tener
  mecanismos independientes de promoción automática.
- El reentrenamiento completo a partir de D20 todavía
  no está orquestado.
- El criterio de mejora mínima de fuga requiere acuerdo
  con el equipo antes de habilitar su aceptación.

Hasta cerrar estos pendientes no debe habilitarse
la promoción desde el tablero.

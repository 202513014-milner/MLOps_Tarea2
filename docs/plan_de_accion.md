# Plan de acción del monitoreo (preliminar)

Responsables, plazos y los umbrales tecnológicos y de KS son preliminares: no hay histórico para calibrarlos.

## Por nivel

| Nivel | Cuándo | Entrega de scores | Responsable | Plazo | Acción |
|---|---|---|---|---|---|
| Estable | Ninguna métrica supera el umbral moderado | Normal | Operación del pipeline | Cierre mensual | Registrar y continuar. |
| Moderado | La métrica más severa es moderada | Con nota | Área de datos | Antes del siguiente mes | Revisar primero por peso SHAP × PSI y comparar con el mes anterior. |
| Alto | Alguna métrica es alta | Marcados "en revisión" | Área de datos y responsable del modelo | 2 días hábiles | Revisar primero por peso SHAP × PSI; verificar fuente, nulos y definiciones; documentar la causa y la decisión. |

La marca "en revisión" es un paso operativo: el pipeline la informa en el reporte, no modifica el archivo de scores.

## Por dimensión

| Dimensión | Qué revisar ante una alerta |
|---|---|
| Datos | Variables prioritarias (SHAP), cambios de definición, nulos, categorías nuevas. |
| Calidad predictiva | PSI del score y de deciles, grupos de ejecución y matriz de transición; avisar a campaña si cambia el volumen por grupo. |
| Tecnológica | Filas y fechas del archivo, logs, tiempo, RAM y CPU frente a la línea base. |

## Según la causa

- **Error de datos:** corregir en la fuente, repetir la inferencia y el monitoreo del mes.
- **Cambio real de población:** mantener en observación; evaluar desempeño cuando llegue el target.
- **Problema de cómputo:** revisar recursos y reintentar la tarea.

En ningún caso se reentrena en la P3 (Sección 7.5).

## Sustento

- La guía pide un semáforo de tres niveles, un plan por nivel y que ninguna alerta reentrene.
- La entrega no se bloquea porque la arquitectura separa scores y monitoreo (D11).
- PSI/KL 0.10 y 0.25 siguen la convención usada en D12.
- SHAP ordena la revisión según lo que usa el modelo; no demuestra causalidad.
- Una alerta de drift no prueba caída de desempeño: eso requiere el target.

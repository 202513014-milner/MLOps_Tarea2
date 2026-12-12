# CI, CD y CT — estado del Proyecto Final

## CI de software

GitHub Actions ejecuta las pruebas, construye la imagen de Airflow y valida la carga de los DAGs con `DagBag`. El equipo reportó la validación conjunta de `integration/proyecto-final` en el run `48741850986`; también reportó CI aprobado en `main`.

El CI no inicia `docker compose`, no dispara DAGs con datos reales ni promueve modelos.

## CD de la plataforma

GitHub Pages publica el tablero estático desde `main`; el equipo confirmó que el despliegue de Pages terminó correctamente.

Airflow y MLflow se ejecutan localmente con Docker Compose. El build de la imagen y la carga de siete DAGs se registraron en `docs/evidencias/validacion_final/`. No se registró allí una prueba de arranque completo del stack ni de sus healthchecks; por eso el despliegue local completo no se declara validado.

## CT y política de modelos

D20 consume el reporte mensual de monitoreo y decide si se debe preparar un challenger. D21 compara champion y challenger sobre los mismos períodos OOT y la misma cohorte.

Para fuga, la política acordada exige, en cada período OOT:
- mejora absoluta de al menos `0.01` en `captura_interes` del top 20 %;
- AUC del challenger igual o superior al del champion; y
- O/E del challenger entre `0.8` y `1.2`.

La comparación registra las versiones, Run IDs, cantidad de filas y `cohorte_hash`. Una decisión favorable queda `pendiente_aprobacion`; no cambia por sí sola el alias `champion`.

El flujo D21 integrado de extremo a extremo corresponde a fuga. Monto y propensión quedan como limitaciones porque falta construir entradas con cohortes comparables y evaluación pareada.

La autorización humana auténtica y el DAG que la verifique no están implementados. Por tanto, la promoción permanece bloqueada. CI y CD no deben ejecutar una promoción automática.

## Evidencia y límites

Las capturas de pruebas locales, build Docker, carga de DAGs y merge están en `docs/evidencias/validacion_final/`. En la ejecución local se omitió `test_syntax` porque el escaneo alcanzó un archivo Big5 dentro de `.venv`; el CI limpio del equipo reportó la suite completa aprobada.

El runner local y un repositorio privado para CD/CT eran extras y no forman parte de esta entrega.
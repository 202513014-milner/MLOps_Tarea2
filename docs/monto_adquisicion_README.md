# Modelo 2 — Monto de adquisición

Paquete modular que se incorpora al repositorio P3 sin reemplazar el código del modelo 1 de propensión. Los módulos se encuentran bajo `src/monto/` para aislar sus imports. Al integrar al repositorio, copia `src/monto/`, `config/monto.yaml`, `main_monto.py`, notebooks y documentación; conserva los `src/*.py` actuales.

## Flujo y archivos

- `src/monto/data.py`: une pN base, pN_data_extra y pN_targets_extra usando `key_value` + `partition`; construye cohorte de compradores y bloquea IDs, fechas técnicas y targets futuros.
- `src/monto/preprocessing.py`: imputación y one-hot dentro del pipeline.
- `src/monto/hpo.py`: búsqueda temporal expansiva de ocho candidatos: Dummy mediana, Ridge, Random Forest, Extra Trees, Gradient Boosting sklearn, CatBoost, XGBoost y LightGBM. Los tres boosters externos se omiten si faltan sus dependencias.
- `src/monto/evaluation.py`: métricas de regresión y `GetBestModel()`. Selecciona menor MAE temporal (con predicción limitada por oferta); desempata por menor error absoluto del total.
- `src/monto/training.py`: ajuste final de campeón en p1–p6, auditoría de compradores cuyo monto real superó la oferta, persistencia y logging opcional.
- `src/monto/backtesting.py`: evaluación fuera de tiempo p7–p12, aplicando el mismo límite al predecir antes de calcular MAE y métricas.
- `src/monto/inference.py`: wrapper de predicción que impone `0 <= monto_estimado <= monto` para las inferencias de la cartera.
- `src/monto/registry.py` y `tracking.py`: artefactos locales y registro MLflow con nombre separado del modelo de propensión. El alias está protegido por una opción explícita.
- `src/monto/parallelism.py`: helper de paralelismo controlado; la búsqueda actual es secuencial para reducir presión de memoria.
- `config/monto.yaml`: cortes, columnas, candidatos, HPO, límites y opciones de registro.
- `main_monto.py`: punto de ejecución por consola.

## Política de límite de monto

La predicción se recorta con `clip(predicción, 0, monto_ofertado)` en la evaluación HPO, la inferencia y el backtesting. El target observado se conserva aunque supere la oferta; no se modifica el valor real para “mejorar” MAE. El entrenamiento calcula la proporción y el máximo porcentaje observado por encima de oferta en p1–p6. El mensaje de Kim anticipa aproximadamente 4.1% y un máximo de 4.3%; el código vuelve a calcularlos con los archivos reales y no fija esos valores a mano. Al aplicar el cap se acepta subestimar esos casos para respetar la regla conservadora.

## Ejecución

Desde la raíz del repositorio, con las dependencias del proyecto activas:

```bash
python main_monto.py --config config/monto.yaml
```

En `data/input` deben estar los CSV p1–p12: `pN_extrac.csv`, `pN_data_extra.csv` y `pN_targets_extra.csv`. La búsqueda y selección usan solo compradores de p1–p6; p7–p12 se reservan al backtesting.

## Métricas y artefactos

MAE capado (soles) es el criterio técnico principal; RMSE es complementaria. La métrica de negocio es el error entre suma predicha (limitada por oferta) y suma real, en soles. HPO, metadatos, modelo local y resultados p7–p12 se escriben en `data/output/model2_monto_adquisicion/`.

MLflow está desactivado en `config/monto.yaml` por defecto. Antes de activarlo, establece `tracking_uri` al servidor correcto y verifica el nombre de registro. El valor predeterminado es `automl-venta-financiera-monto-adquisicion`; nunca se usa el registro de propensión. `promote_champion` permanece falso por defecto.

## Relación con el pipeline anterior

El `GetBestModel()` de clasificación del parcial usa criterios para un target binario y no se invoca aquí. Su contraparte de regresión está en `src/monto/evaluation.py` y toma HPO temporal p4–p6; las particiones p7–p12 no influyen en selección. `src/monto/training.py` reajusta la configuración elegida con todos los compradores de p1–p6.

## Modelo campeón

Selección y evaluación del campeón. Se seleccionó XGBoost por obtener el menor MAE promedio en la validación temporal p4–p6: S/ 1,447.95; su RMSE fue S/ 2,865.00 y su error absoluto agregado medio, S/ 269,282. Para respetar la regla de negocio, las predicciones se limitan al intervalo entre cero y el monto ofertado (monto). En el backtesting fuera de tiempo p7–p12, el MAE fue de S/ 1,543.51 en p7, S/ 1,609.06 en p8, S/ 1,436.93 en p9, S/ 1,605.55 en p10, S/ 1,650.60 en p11 y S/ 1,622.68 en p12. El error absoluto agregado relativo fue, respectivamente, 0.255 %, 0.264 %, 0.123 %, 0.065 %, 0.578 % y 0.267 %; p11 presentó el valor más alto de los seis meses evaluados.

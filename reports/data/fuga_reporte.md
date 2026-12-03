# Modelo de fuga (cancela_3m)

Campeón: **catb** | registro `cartera-fuga` v4 | 10 variables | corrida `fuga-af878e39e1f7cde1`

## Validación temporal (p4, p5, p6)

Cortes con rezago de 3 meses: p1 → p4; p1, p2 → p5; p1, p2, p3 → p6.

Métrica de negocio: interés en riesgo capturado en el top 20% ordenando por probabilidad calibrada × interés.

| Modelo | AUC | Decay % | Interés capturado top 20% | Pasa filtros | Campeón |
|---|---|---|---|---|---|
| catb | 0.7741 | 2.15 | 0.6072 | sí | ★ |
| xgb | 0.7749 | 1.51 | 0.6002 | sí |  |
| gradient_boosting_sklearn | 0.7736 | 5.25 | 0.5970 | sí |  |
| ridge_classifier | 0.7539 | -1.45 | 0.5926 | sí |  |
| logistic_regression | 0.7560 | -1.55 | 0.5921 | sí |  |
| random_forest | 0.7699 | 5.07 | 0.5879 | sí |  |
| extra_trees | 0.7553 | 7.70 | 0.5828 | sí |  |
| adaboost | 0.7624 | 0.09 | 0.5821 | sí |  |
| lgbm | 0.7702 | 5.15 | 0.5810 | sí |  |

Referencias con el campeón (top 20%): ordenar solo por interés, sin modelo, 0.4373; solo por probabilidad, 0.2015.

Campeón según el corte (sensibilidad, no cambia la elección): 10%: xgb, 20%: catb, 30%: catb

## Backtesting del campeón calibrado (p7–p9)

| Mes | n | AUC | Tasa real | Prob. media | Sin calibrar | Top 10% | Top 20% | Top 30% | Solo prob. 20% | Solo interés 20% |
|---|---|---|---|---|---|---|---|---|---|---|
| p7 | 8164 | 0.7555 | 0.115 | 0.137 | 0.437 | 0.434 | 0.608 | 0.716 | 0.182 | 0.547 |
| p8 | 11553 | 0.7532 | 0.114 | 0.123 | 0.394 | 0.442 | 0.634 | 0.737 | 0.166 | 0.480 |
| p9 | 8825 | 0.7618 | 0.118 | 0.132 | 0.416 | 0.484 | 0.663 | 0.788 | 0.169 | 0.516 |

## Limitaciones

- `cancela_3m` madura 3 meses después. La validación respeta ese rezago. El modelo final usa p1–p6, que se conoce completo recién en p9: solo p9 es prueba limpia; p7 y p8 son de referencia.
- La validación entrena con 1 a 3 meses, menos que el modelo final.
- La validación con rezago se corrigió después de ver las corridas anteriores.
- Las variables se eligieron con SHAP y se compararon en los mismos meses de validación (p4–p6): el resultado de validación puede ser optimista.
- El interés en riesgo es una aproximación (monto × TEA × plazo) para comparar modelos.
- El corte de 20 % es un supuesto de capacidad de gestión.
- La métrica se cambió (de ordenar por probabilidad a probabilidad × interés) después de ver la primera corrida, que capturaba menos que el azar.
- El interés pesa mucho en esta métrica: comparar siempre contra ordenar solo por interés.

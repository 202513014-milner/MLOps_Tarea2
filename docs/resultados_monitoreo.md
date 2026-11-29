# Resultados del monitoreo p7-p10

## Semaforo por mes

| Mes | Clientes | PSI score | Var. alta / moderada | Datos | Calidad predictiva | Tecnologica | General |
|---|---:|---:|---|---|---|---|---|
| p7 | 244666 | 0.0027 | 0 / 2 | moderado | estable | estable | moderado |
| p8 | 240726 | 0.0092 | 1 / 2 | alto | estable | estable | alto |
| p9 | 263753 | 0.0191 | 3 / 2 | alto | estable | estable | alto |
| p10 | 317378 | 0.0379 | 3 / 1 | alto | estable | moderado | alto |

## Extra: PSI frente a Kolmogorov-Smirnov (variables numericas)

| Mes | Alertan ambas | Solo PSI | Solo KS |
|---|---|---|---|
| p7 | ctd_camptototrcnl06m, senthtml_1m | - | cre_sldtotfinprm03, ctd_camptotm01, ctd_sms_received |
| p8 | ctd_camptototrcnl06m, ctd_sms_received, senthtml_1m | - | cre_sldtotfinprm03, ingreso_neto, pas_1m_avg3m |
| p9 | ctd_camptot06m, ctd_camptototrcnl06m, ctd_sms_received, senthtml_1m | - | avg_sald_pas_3m, cre_lin_tc_rccibk_m07, ctd_campecsm01, ctd_camptotm01, ctd_entrdm01, dif_contacto_efectivo_10meses, dif_no_gestionado_4meses, ingreso_neto, max_campecs06m, max_usotcribksf06m, mnt_ptm, monto_consumos_ecommerce_tc, pas_1m_avg3m, pct_usotcrm01, prom_score_acepta_12meses, prom_uso_tc_rccsf3m, telefonos_6meses |
| p10 | ctd_camptototrcnl06m, mnt_ptm, senthtml_1m | - | ant_ultprdallsf, avg_sald_pas_3m, cre_lin_tc_rccibk_m07, cre_sldtotfinprm03, ctd_campecsm01, ctd_sms_received, dif_contacto_efectivo_10meses, dif_no_gestionado_4meses, ingreso_neto, lin_tcrrstsf03m, max_usotcribksf06m, monto, nro_transfer_6m, pas_1m_avg3m, pas_avg6m_max12m, pct_usotcrm01, prm_lintcribksf03m, prm_saltotrdpj03m, prom_score_acepta_12meses, prom_uso_tc_rccsf3m, telefonos_6meses |

## Extra: etapa en la que aparece el drift

| Mes | Entrada y preprocesada | Solo entrada | Solo preprocesada |
|---|---|---|---|
| p7 | ctd_camptototrcnl06m | senthtml_1m | - |
| p8 | ctd_camptototrcnl06m, ctd_sms_received, senthtml_1m | - | - |
| p9 | ctd_camptot06m, ctd_camptototrcnl06m, ctd_sms_received, senthtml_1m, grp_campecs06m | - | ctd_campecsm01, max_campecs06m, ctd_camptotm01 |
| p10 | mnt_ptm, ctd_camptototrcnl06m, senthtml_1m, grp_campecs06m | - | ctd_campecsm01 |

## SHAP: contribucion y prioridad

| Mes | PSI ponderado | Alertas prioritarias | Primeras 3 por peso x PSI |
|---|---:|---|---|
| p7 | 0.0054 | - | senthtml_1m, ctd_sms_received, ctd_camptototrcnl06m |
| p8 | 0.0192 | ctd_sms_received | ctd_sms_received, senthtml_1m, ctd_camptototrcnl06m |
| p9 | 0.0620 | grp_campecs06m, ctd_sms_received, ctd_camptot06m | grp_campecs06m, ctd_camptototrcnl06m, senthtml_1m |
| p10 | 0.0776 | grp_campecs06m, mnt_ptm | senthtml_1m, ctd_camptototrcnl06m, grp_campecs06m |

## Revisar

Variables de entrada con un solo intervalo de valores (el PSI solo ve cambios en nulos): ctd_campecsm01, max_campecs06m, bpitrx_1m, prm_svprmlibdis06m, flg_saltotppe12m

# Soft labels · DoRA

| modelo | tecnica | T | h_media_treino | val_auroc | val_log_loss | test_auroc | test_accuracy | test_log_loss | test_brier | test_ece | params_treinaveis_pct | treino_min | split_verificado |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | dora | 0.0003125 | 0.6655 | 0.6694 | 0.6505 | 0.6893 | 0.6300 | 0.6453 | 0.2265 | 0.0631 | 0.2585 | 1.0 | sim |
| Bekko | dora | 0.00125 | 0.6285 | 0.7119 | 0.6222 | 0.7261 | 0.6706 | 0.6117 | 0.2118 | 0.0393 | 0.2714 | 1.2 | sim |
| BERTimbau base | dora | 0.02 | 0.5737 | 0.8150 | 0.5341 | 0.8208 | 0.7430 | 0.5283 | 0.1746 | 0.0345 | 0.5584 | 1.9 | sim |
| E5 Base | dora | 0.02 | 0.5584 | 0.8141 | 0.5282 | 0.8283 | 0.7511 | 0.5156 | 0.1702 | 0.0346 | 0.2188 | 1.8 | sim |
| BERT Large PT | dora | 0.02 | 0.4799 | 0.8481 | 0.4844 | 0.8398 | 0.7542 | 0.4971 | 0.1643 | 0.0452 | 0.4851 | 5.0 | sim |
| BGE-M3 | dora | 0.02 | 0.5013 | 0.8398 | 0.4955 | 0.8372 | 0.7471 | 0.5001 | 0.1653 | 0.0512 | 0.2857 | 4.5 | sim |

`T` escolhido pelo critério configurado em `temperature_selection`; as colunas `test_*` não participaram da escolha. Uma única semente.


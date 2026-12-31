# Soft labels · rsLoRA

| modelo | tecnica | T | h_media_treino | val_auroc | val_log_loss | test_auroc | test_accuracy | test_log_loss | test_brier | test_ece | params_treinaveis_pct | treino_min | split_verificado |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | rslora | 0.00015625 | 0.6699 | 0.6587 | 0.6534 | 0.6835 | 0.6244 | 0.6457 | 0.2271 | 0.0556 | 0.2507 | 0.8 | sim |
| Bekko | rslora | 0.02 | 0.6043 | 0.8006 | 0.5524 | 0.8084 | 0.7293 | 0.5459 | 0.1824 | 0.0533 | 0.2593 | 0.9 | sim |
| BERTimbau base | rslora | 0.02 | 0.4957 | 0.8486 | 0.4808 | 0.8516 | 0.7613 | 0.4815 | 0.1582 | 0.0434 | 0.5415 | 1.4 | sim |
| E5 Base | rslora | 0.02 | 0.5225 | 0.8319 | 0.5060 | 0.8415 | 0.7532 | 0.4953 | 0.1631 | 0.0403 | 0.2121 | 1.3 | sim |
| BERT Large PT | rslora | 0.02 | 0.4312 | 0.8635 | 0.4655 | 0.8571 | 0.7663 | 0.4795 | 0.1582 | 0.0577 | 0.4704 | 3.7 | sim |
| BGE-M3 | rslora | 0.02 | 0.4328 | 0.8498 | 0.4896 | 0.8462 | 0.7598 | 0.4988 | 0.1648 | 0.0639 | 0.2770 | 3.4 | sim |

`T` escolhido pelo critério configurado em `temperature_selection`; as colunas `test_*` não participaram da escolha. Uma única semente.


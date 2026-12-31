# Soft labels · Full

| modelo | tecnica | T | h_media_treino | val_auroc | val_log_loss | test_auroc | test_accuracy | test_log_loss | test_brier | test_ece | params_treinaveis_pct | treino_min | split_verificado |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | full | 0.02 | 0.5502 | 0.8336 | 0.5053 | 0.8396 | 0.7709 | 0.4998 | 0.1634 | 0.0524 | 100.0000 | 3.9 | sim |
| Bekko | full | 0.02 | 0.5360 | 0.8333 | 0.5042 | 0.8347 | 0.7557 | 0.5038 | 0.1662 | 0.0320 | 100.0000 | 4.0 | sim |
| BERTimbau base | full | 0.02 | 0.3461 | 0.8622 | 0.4866 | 0.8623 | 0.7669 | 0.4990 | 0.1622 | 0.0916 | 100.0000 | 3.9 | sim |
| E5 Base | full | 0.02 | 0.3918 | 0.8522 | 0.4843 | 0.8600 | 0.7684 | 0.4789 | 0.1573 | 0.0623 | 100.0000 | 6.3 | sim |
| BERT Large PT | full | 0.02 | 0.3229 | 0.8703 | 0.4792 | 0.8691 | 0.7724 | 0.4918 | 0.1585 | 0.0945 | 100.0000 | 14.5 | sim |
| BGE-M3 | full | 0.02 | 0.3411 | 0.8624 | 0.4879 | 0.8630 | 0.7729 | 0.4934 | 0.1595 | 0.0822 | 100.0000 | 19.6 | sim |

`T` escolhido pelo critério configurado em `temperature_selection`; as colunas `test_*` não participaram da escolha. Uma única semente.


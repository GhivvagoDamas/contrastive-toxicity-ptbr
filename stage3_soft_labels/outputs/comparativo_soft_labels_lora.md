# Soft labels · LoRA

| modelo | tecnica | T | h_media_treino | val_auroc | val_log_loss | test_auroc | test_accuracy | test_log_loss | test_brier | test_ece | params_treinaveis_pct | treino_min | split_verificado |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM | lora | 0.0003125 | 0.6649 | 0.6694 | 0.6503 | 0.6892 | 0.6320 | 0.6452 | 0.2264 | 0.0612 | 0.2507 | 0.7 | sim |
| Bekko | lora | 0.00125 | 0.6291 | 0.7117 | 0.6223 | 0.7263 | 0.6685 | 0.6117 | 0.2118 | 0.0389 | 0.2593 | 0.9 | sim |
| BERTimbau base | lora | 0.02 | 0.5816 | 0.8134 | 0.5373 | 0.8186 | 0.7415 | 0.5323 | 0.1760 | 0.0483 | 0.5415 | 1.4 | sim |
| E5 Base | lora | 0.02 | 0.5588 | 0.8139 | 0.5284 | 0.8281 | 0.7511 | 0.5158 | 0.1703 | 0.0338 | 0.2121 | 1.3 | sim |
| BERT Large PT | lora | 0.02 | 0.5276 | 0.8534 | 0.4807 | 0.8514 | 0.7684 | 0.4843 | 0.1582 | 0.0344 | 0.4704 | 3.8 | sim |
| BGE-M3 | lora | 0.02 | 0.5029 | 0.8390 | 0.4968 | 0.8370 | 0.7481 | 0.5011 | 0.1657 | 0.0505 | 0.2770 | 3.4 | sim |

`T` escolhido pelo critério configurado em `temperature_selection`; as colunas `test_*` não participaram da escolha. Uma única semente.


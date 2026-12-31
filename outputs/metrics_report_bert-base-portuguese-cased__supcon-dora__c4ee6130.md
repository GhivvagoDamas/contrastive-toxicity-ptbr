# Experiment Report · bert-base-portuguese-cased__supcon-dora__c4ee6130

- Model: `neuralmind/bert-base-portuguese-cased` · Technique: `dora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5989 | 0.6627 | +0.0638 |
| Accuracy@5 | 0.9609 | 0.9600 | -0.0010 |
| Accuracy@10 | 0.9971 | 0.9862 | -0.0110 |
| MAP | 0.5283 | 0.6277 | +0.0995 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3438 | 0.0312 | -0.3125 |
| Accuracy@5 | 0.4375 | 0.0938 | -0.3438 |
| Accuracy@10 | 0.5000 | 0.0938 | -0.4062 |
| MAP | 0.3453 | 0.0317 | -0.3135 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6248 | 0.6768 | +0.0520 |
| Accuracy@5 | 0.9671 | 0.9589 | -0.0081 |
| Accuracy@10 | 0.9971 | 0.9905 | -0.0067 |
| MAP | 0.5304 | 0.6301 | +0.0997 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1429 | 0.0000 | -0.1429 |
| Accuracy@10 | 0.1786 | 0.0357 | -0.1429 |
| MAP | 0.1260 | 0.0121 | -0.1140 |

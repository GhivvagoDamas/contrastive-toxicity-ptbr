# Experiment Report · bert-base-portuguese-cased__supcon-rslora__f39fb15c

- Model: `neuralmind/bert-base-portuguese-cased` · Technique: `rslora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5989 | 0.7008 | +0.1020 |
| Accuracy@5 | 0.9609 | 0.9533 | -0.0076 |
| Accuracy@10 | 0.9971 | 0.9838 | -0.0133 |
| MAP | 0.5283 | 0.6645 | +0.1362 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3438 | 0.0625 | -0.2812 |
| Accuracy@5 | 0.4375 | 0.0938 | -0.3438 |
| Accuracy@10 | 0.5000 | 0.1250 | -0.3750 |
| MAP | 0.3453 | 0.0421 | -0.3031 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6248 | 0.6821 | +0.0573 |
| Accuracy@5 | 0.9671 | 0.9656 | -0.0014 |
| Accuracy@10 | 0.9971 | 0.9890 | -0.0081 |
| MAP | 0.5304 | 0.6592 | +0.1288 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1429 | 0.0000 | -0.1429 |
| Accuracy@10 | 0.1786 | 0.0000 | -0.1786 |
| MAP | 0.1260 | 0.0031 | -0.1229 |

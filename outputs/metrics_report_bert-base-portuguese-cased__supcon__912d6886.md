# Experiment Report · bert-base-portuguese-cased__supcon__912d6886

- Model: `neuralmind/bert-base-portuguese-cased` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5989 | 0.7408 | +0.1420 |
| Accuracy@5 | 0.9609 | 0.9643 | +0.0033 |
| Accuracy@10 | 0.9971 | 0.9819 | -0.0152 |
| MAP | 0.5283 | 0.6910 | +0.1628 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3438 | 0.0000 | -0.3438 |
| Accuracy@5 | 0.4375 | 0.1250 | -0.3125 |
| Accuracy@10 | 0.5000 | 0.1250 | -0.3750 |
| MAP | 0.3453 | 0.0288 | -0.3164 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6248 | 0.6897 | +0.0649 |
| Accuracy@5 | 0.9671 | 0.9613 | -0.0057 |
| Accuracy@10 | 0.9971 | 0.9833 | -0.0138 |
| MAP | 0.5304 | 0.6792 | +0.1489 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1429 | 0.0000 | -0.1429 |
| Accuracy@10 | 0.1786 | 0.0000 | -0.1786 |
| MAP | 0.1260 | 0.0051 | -0.1209 |

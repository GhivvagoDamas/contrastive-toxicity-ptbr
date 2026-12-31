# Experiment Report · bert-base-portuguese-cased__supcon-lora__44e09244

- Model: `neuralmind/bert-base-portuguese-cased` · Technique: `lora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5989 | 0.6689 | +0.0700 |
| Accuracy@5 | 0.9609 | 0.9557 | -0.0052 |
| Accuracy@10 | 0.9971 | 0.9871 | -0.0100 |
| MAP | 0.5283 | 0.6259 | +0.0976 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3438 | 0.0312 | -0.3125 |
| Accuracy@5 | 0.4375 | 0.0938 | -0.3438 |
| Accuracy@10 | 0.5000 | 0.1250 | -0.3750 |
| MAP | 0.3453 | 0.0297 | -0.3156 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6248 | 0.6659 | +0.0411 |
| Accuracy@5 | 0.9671 | 0.9580 | -0.0091 |
| Accuracy@10 | 0.9971 | 0.9895 | -0.0076 |
| MAP | 0.5304 | 0.6296 | +0.0992 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1429 | 0.0357 | -0.1071 |
| Accuracy@10 | 0.1786 | 0.1071 | -0.0714 |
| MAP | 0.1260 | 0.0216 | -0.1044 |

# Experiment Report · bert-large-portuguese-cased__supcon-dora__116d9f4d

- Model: `neuralmind/bert-large-portuguese-cased` · Technique: `dora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6131 | 0.6927 | +0.0796 |
| Accuracy@5 | 0.9695 | 0.9595 | -0.0100 |
| Accuracy@10 | 0.9971 | 0.9876 | -0.0095 |
| MAP | 0.5310 | 0.6539 | +0.1229 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4062 | 0.0312 | -0.3750 |
| Accuracy@5 | 0.4688 | 0.0625 | -0.4062 |
| Accuracy@10 | 0.5000 | 0.0625 | -0.4375 |
| MAP | 0.3651 | 0.0267 | -0.3384 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6210 | 0.6692 | +0.0482 |
| Accuracy@5 | 0.9723 | 0.9604 | -0.0119 |
| Accuracy@10 | 0.9947 | 0.9890 | -0.0057 |
| MAP | 0.5335 | 0.6446 | +0.1111 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1786 | 0.0357 | -0.1429 |
| Accuracy@10 | 0.1786 | 0.0357 | -0.1429 |
| MAP | 0.1412 | 0.0205 | -0.1207 |

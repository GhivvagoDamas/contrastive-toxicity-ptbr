# Experiment Report · bge-m3__supcon-dora__9e4c62d3

- Model: `BAAI/bge-m3` · Technique: `dora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6079 | 0.7027 | +0.0948 |
| Accuracy@5 | 0.9714 | 0.9662 | -0.0052 |
| Accuracy@10 | 0.9962 | 0.9905 | -0.0057 |
| MAP | 0.5232 | 0.6543 | +0.1311 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.0625 | -0.6875 |
| Accuracy@5 | 0.8750 | 0.1250 | -0.7500 |
| Accuracy@10 | 0.8750 | 0.1562 | -0.7188 |
| MAP | 0.7646 | 0.0456 | -0.7190 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6024 | 0.6654 | +0.0630 |
| Accuracy@5 | 0.9637 | 0.9575 | -0.0062 |
| Accuracy@10 | 0.9976 | 0.9905 | -0.0072 |
| MAP | 0.5233 | 0.6499 | +0.1266 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3571 | 0.2143 | -0.1429 |
| Accuracy@5 | 0.4643 | 0.2143 | -0.2500 |
| Accuracy@10 | 0.5357 | 0.2143 | -0.3214 |
| MAP | 0.4238 | 0.2151 | -0.2088 |

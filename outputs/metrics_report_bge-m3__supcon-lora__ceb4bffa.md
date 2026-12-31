# Experiment Report · bge-m3__supcon-lora__ceb4bffa

- Model: `BAAI/bge-m3` · Technique: `lora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6079 | 0.6984 | +0.0905 |
| Accuracy@5 | 0.9714 | 0.9657 | -0.0057 |
| Accuracy@10 | 0.9962 | 0.9900 | -0.0062 |
| MAP | 0.5232 | 0.6531 | +0.1299 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.0312 | -0.7188 |
| Accuracy@5 | 0.8750 | 0.1562 | -0.7188 |
| Accuracy@10 | 0.8750 | 0.1562 | -0.7188 |
| MAP | 0.7646 | 0.0417 | -0.7229 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6024 | 0.6592 | +0.0568 |
| Accuracy@5 | 0.9637 | 0.9551 | -0.0086 |
| Accuracy@10 | 0.9976 | 0.9885 | -0.0091 |
| MAP | 0.5233 | 0.6494 | +0.1261 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3571 | 0.1786 | -0.1786 |
| Accuracy@5 | 0.4643 | 0.2143 | -0.2500 |
| Accuracy@10 | 0.5357 | 0.2143 | -0.3214 |
| MAP | 0.4238 | 0.1867 | -0.2372 |

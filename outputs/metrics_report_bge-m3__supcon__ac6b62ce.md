# Experiment Report · bge-m3__supcon__ac6b62ce

- Model: `BAAI/bge-m3` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6079 | 0.7294 | +0.1215 |
| Accuracy@5 | 0.9714 | 0.9457 | -0.0257 |
| Accuracy@10 | 0.9962 | 0.9767 | -0.0195 |
| MAP | 0.5232 | 0.7023 | +0.1791 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.1562 | -0.5938 |
| Accuracy@5 | 0.8750 | 0.2500 | -0.6250 |
| Accuracy@10 | 0.8750 | 0.2812 | -0.5938 |
| MAP | 0.7646 | 0.1451 | -0.6195 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6024 | 0.7122 | +0.1098 |
| Accuracy@5 | 0.9637 | 0.9461 | -0.0177 |
| Accuracy@10 | 0.9976 | 0.9771 | -0.0205 |
| MAP | 0.5233 | 0.6954 | +0.1720 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3571 | 0.2143 | -0.1429 |
| Accuracy@5 | 0.4643 | 0.2143 | -0.2500 |
| Accuracy@10 | 0.5357 | 0.2143 | -0.3214 |
| MAP | 0.4238 | 0.2161 | -0.2078 |

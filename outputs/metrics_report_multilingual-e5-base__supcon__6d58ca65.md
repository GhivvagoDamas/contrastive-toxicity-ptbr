# Experiment Report · multilingual-e5-base__supcon__6d58ca65

- Model: `intfloat/multilingual-e5-base` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6027 | 0.7261 | +0.1234 |
| Accuracy@5 | 0.9762 | 0.9485 | -0.0276 |
| Accuracy@10 | 0.9986 | 0.9781 | -0.0205 |
| MAP | 0.5254 | 0.6902 | +0.1648 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5312 | 0.2500 | -0.2812 |
| Accuracy@5 | 0.6250 | 0.3125 | -0.3125 |
| Accuracy@10 | 0.6875 | 0.3125 | -0.3750 |
| MAP | 0.5120 | 0.2110 | -0.3010 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6014 | 0.7184 | +0.1169 |
| Accuracy@5 | 0.9699 | 0.9489 | -0.0210 |
| Accuracy@10 | 0.9947 | 0.9699 | -0.0248 |
| MAP | 0.5275 | 0.6945 | +0.1670 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2857 | 0.1786 | -0.1071 |
| Accuracy@5 | 0.3571 | 0.2143 | -0.1429 |
| Accuracy@10 | 0.3929 | 0.2500 | -0.1429 |
| MAP | 0.3213 | 0.1963 | -0.1250 |

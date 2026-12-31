# Experiment Report · multilingual-e5-base__supcon-dora__7da643d9

- Model: `intfloat/multilingual-e5-base` · Technique: `dora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6027 | 0.6932 | +0.0905 |
| Accuracy@5 | 0.9762 | 0.9566 | -0.0195 |
| Accuracy@10 | 0.9986 | 0.9848 | -0.0138 |
| MAP | 0.5254 | 0.6416 | +0.1162 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5312 | 0.1562 | -0.3750 |
| Accuracy@5 | 0.6250 | 0.2500 | -0.3750 |
| Accuracy@10 | 0.6875 | 0.2812 | -0.4062 |
| MAP | 0.5120 | 0.1412 | -0.3708 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6014 | 0.6964 | +0.0950 |
| Accuracy@5 | 0.9699 | 0.9542 | -0.0158 |
| Accuracy@10 | 0.9947 | 0.9780 | -0.0167 |
| MAP | 0.5275 | 0.6503 | +0.1229 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2857 | 0.2143 | -0.0714 |
| Accuracy@5 | 0.3571 | 0.2500 | -0.1071 |
| Accuracy@10 | 0.3929 | 0.2500 | -0.1429 |
| MAP | 0.3213 | 0.2349 | -0.0864 |

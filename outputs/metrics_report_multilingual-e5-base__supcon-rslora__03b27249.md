# Experiment Report · multilingual-e5-base__supcon-rslora__03b27249

- Model: `intfloat/multilingual-e5-base` · Technique: `rslora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6027 | 0.7156 | +0.1129 |
| Accuracy@5 | 0.9762 | 0.9471 | -0.0291 |
| Accuracy@10 | 0.9986 | 0.9814 | -0.0172 |
| MAP | 0.5254 | 0.6595 | +0.1340 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5312 | 0.1562 | -0.3750 |
| Accuracy@5 | 0.6250 | 0.2188 | -0.4062 |
| Accuracy@10 | 0.6875 | 0.2500 | -0.4375 |
| MAP | 0.5120 | 0.1286 | -0.3834 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6014 | 0.7117 | +0.1103 |
| Accuracy@5 | 0.9699 | 0.9547 | -0.0153 |
| Accuracy@10 | 0.9947 | 0.9809 | -0.0138 |
| MAP | 0.5275 | 0.6665 | +0.1390 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2857 | 0.2500 | -0.0357 |
| Accuracy@5 | 0.3571 | 0.2857 | -0.0714 |
| Accuracy@10 | 0.3929 | 0.2857 | -0.1071 |
| MAP | 0.3213 | 0.2687 | -0.0526 |

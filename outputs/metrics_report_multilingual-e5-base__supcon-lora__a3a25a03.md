# Experiment Report · multilingual-e5-base__supcon-lora__a3a25a03

- Model: `intfloat/multilingual-e5-base` · Technique: `lora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6027 | 0.6927 | +0.0900 |
| Accuracy@5 | 0.9762 | 0.9566 | -0.0195 |
| Accuracy@10 | 0.9986 | 0.9848 | -0.0138 |
| MAP | 0.5254 | 0.6415 | +0.1161 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5312 | 0.1562 | -0.3750 |
| Accuracy@5 | 0.6250 | 0.2500 | -0.3750 |
| Accuracy@10 | 0.6875 | 0.2812 | -0.4062 |
| MAP | 0.5120 | 0.1414 | -0.3706 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6014 | 0.6974 | +0.0959 |
| Accuracy@5 | 0.9699 | 0.9547 | -0.0153 |
| Accuracy@10 | 0.9947 | 0.9785 | -0.0162 |
| MAP | 0.5275 | 0.6502 | +0.1227 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2857 | 0.2143 | -0.0714 |
| Accuracy@5 | 0.3571 | 0.2500 | -0.1071 |
| Accuracy@10 | 0.3929 | 0.2500 | -0.1429 |
| MAP | 0.3213 | 0.2349 | -0.0864 |

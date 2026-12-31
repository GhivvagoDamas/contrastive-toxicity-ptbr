# Experiment Report · bert-large-portuguese-cased__supcon-lora__b2de8738

- Model: `neuralmind/bert-large-portuguese-cased` · Technique: `lora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6131 | 0.7132 | +0.1000 |
| Accuracy@5 | 0.9695 | 0.9566 | -0.0129 |
| Accuracy@10 | 0.9971 | 0.9852 | -0.0119 |
| MAP | 0.5310 | 0.6608 | +0.1298 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4062 | 0.1562 | -0.2500 |
| Accuracy@5 | 0.4688 | 0.1875 | -0.2812 |
| Accuracy@10 | 0.5000 | 0.2188 | -0.2812 |
| MAP | 0.3651 | 0.1046 | -0.2605 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6210 | 0.6840 | +0.0630 |
| Accuracy@5 | 0.9723 | 0.9613 | -0.0110 |
| Accuracy@10 | 0.9947 | 0.9885 | -0.0062 |
| MAP | 0.5335 | 0.6547 | +0.1211 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1786 | 0.0000 | -0.1786 |
| Accuracy@10 | 0.1786 | 0.0357 | -0.1429 |
| MAP | 0.1412 | 0.0064 | -0.1348 |

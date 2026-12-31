# Experiment Report · bert-large-portuguese-cased__supcon-rslora__bc904c87

- Model: `neuralmind/bert-large-portuguese-cased` · Technique: `rslora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6131 | 0.7056 | +0.0924 |
| Accuracy@5 | 0.9695 | 0.9586 | -0.0110 |
| Accuracy@10 | 0.9971 | 0.9852 | -0.0119 |
| MAP | 0.5310 | 0.6770 | +0.1460 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4062 | 0.1250 | -0.2812 |
| Accuracy@5 | 0.4688 | 0.1875 | -0.2812 |
| Accuracy@10 | 0.5000 | 0.2188 | -0.2812 |
| MAP | 0.3651 | 0.0971 | -0.2680 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6210 | 0.6835 | +0.0625 |
| Accuracy@5 | 0.9723 | 0.9704 | -0.0019 |
| Accuracy@10 | 0.9947 | 0.9890 | -0.0057 |
| MAP | 0.5335 | 0.6650 | +0.1315 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0000 | -0.1071 |
| Accuracy@5 | 0.1786 | 0.0000 | -0.1786 |
| Accuracy@10 | 0.1786 | 0.0000 | -0.1786 |
| MAP | 0.1412 | 0.0020 | -0.1392 |

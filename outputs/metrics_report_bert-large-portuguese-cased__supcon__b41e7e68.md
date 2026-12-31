# Experiment Report · bert-large-portuguese-cased__supcon__b41e7e68

- Model: `neuralmind/bert-large-portuguese-cased` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6131 | 0.7323 | +0.1191 |
| Accuracy@5 | 0.9695 | 0.9638 | -0.0057 |
| Accuracy@10 | 0.9971 | 0.9881 | -0.0091 |
| MAP | 0.5310 | 0.6963 | +0.1653 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4062 | 0.1250 | -0.2812 |
| Accuracy@5 | 0.4688 | 0.1875 | -0.2812 |
| Accuracy@10 | 0.5000 | 0.2188 | -0.2812 |
| MAP | 0.3651 | 0.1175 | -0.2476 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6210 | 0.7103 | +0.0893 |
| Accuracy@5 | 0.9723 | 0.9527 | -0.0196 |
| Accuracy@10 | 0.9947 | 0.9790 | -0.0158 |
| MAP | 0.5335 | 0.6909 | +0.1574 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.1071 | 0.0357 | -0.0714 |
| Accuracy@5 | 0.1786 | 0.0357 | -0.1429 |
| Accuracy@10 | 0.1786 | 0.0357 | -0.1429 |
| MAP | 0.1412 | 0.0398 | -0.1014 |

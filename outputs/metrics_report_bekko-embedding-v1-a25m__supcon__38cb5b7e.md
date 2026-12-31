# Experiment Report · bekko-embedding-v1-a25m__supcon__38cb5b7e

- Model: `hotchpotch/bekko-embedding-v1-a25m` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6127 | 0.7008 | +0.0881 |
| Accuracy@5 | 0.9762 | 0.9547 | -0.0214 |
| Accuracy@10 | 0.9981 | 0.9862 | -0.0119 |
| MAP | 0.5177 | 0.6498 | +0.1321 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.1562 | -0.5938 |
| Accuracy@5 | 0.8438 | 0.2500 | -0.5938 |
| Accuracy@10 | 0.8750 | 0.4062 | -0.4688 |
| MAP | 0.7505 | 0.2062 | -0.5443 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5637 | 0.6768 | +0.1131 |
| Accuracy@5 | 0.9723 | 0.9499 | -0.0224 |
| Accuracy@10 | 0.9981 | 0.9785 | -0.0196 |
| MAP | 0.5191 | 0.6430 | +0.1239 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4286 | 0.1429 | -0.2857 |
| Accuracy@5 | 0.5357 | 0.1429 | -0.3929 |
| Accuracy@10 | 0.6071 | 0.1429 | -0.4643 |
| MAP | 0.4776 | 0.1458 | -0.3318 |

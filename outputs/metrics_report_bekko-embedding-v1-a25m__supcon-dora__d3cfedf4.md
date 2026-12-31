# Experiment Report · bekko-embedding-v1-a25m__supcon-dora__d3cfedf4

- Model: `hotchpotch/bekko-embedding-v1-a25m` · Technique: `dora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6127 | 0.5755 | -0.0372 |
| Accuracy@5 | 0.9762 | 0.9714 | -0.0048 |
| Accuracy@10 | 0.9981 | 0.9986 | +0.0005 |
| MAP | 0.5177 | 0.5235 | +0.0057 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.4375 | -0.3125 |
| Accuracy@5 | 0.8438 | 0.6250 | -0.2188 |
| Accuracy@10 | 0.8750 | 0.6562 | -0.2188 |
| MAP | 0.7505 | 0.4928 | -0.2577 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5637 | 0.5771 | +0.0134 |
| Accuracy@5 | 0.9723 | 0.9728 | +0.0005 |
| Accuracy@10 | 0.9981 | 0.9971 | -0.0010 |
| MAP | 0.5191 | 0.5246 | +0.0056 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4286 | 0.2143 | -0.2143 |
| Accuracy@5 | 0.5357 | 0.3214 | -0.2143 |
| Accuracy@10 | 0.6071 | 0.3214 | -0.2857 |
| MAP | 0.4776 | 0.2615 | -0.2161 |

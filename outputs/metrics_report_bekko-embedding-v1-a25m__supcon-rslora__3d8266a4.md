# Experiment Report · bekko-embedding-v1-a25m__supcon-rslora__3d8266a4

- Model: `hotchpotch/bekko-embedding-v1-a25m` · Technique: `rslora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6127 | 0.6465 | +0.0338 |
| Accuracy@5 | 0.9762 | 0.9609 | -0.0152 |
| Accuracy@10 | 0.9981 | 0.9938 | -0.0043 |
| MAP | 0.5177 | 0.6141 | +0.0963 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.0312 | -0.7188 |
| Accuracy@5 | 0.8438 | 0.0312 | -0.8125 |
| Accuracy@10 | 0.8750 | 0.0625 | -0.8125 |
| MAP | 0.7505 | 0.0254 | -0.7251 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5637 | 0.6473 | +0.0835 |
| Accuracy@5 | 0.9723 | 0.9504 | -0.0220 |
| Accuracy@10 | 0.9981 | 0.9895 | -0.0086 |
| MAP | 0.5191 | 0.6152 | +0.0962 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4286 | 0.0000 | -0.4286 |
| Accuracy@5 | 0.5357 | 0.0000 | -0.5357 |
| Accuracy@10 | 0.6071 | 0.0000 | -0.6071 |
| MAP | 0.4776 | 0.0028 | -0.4748 |

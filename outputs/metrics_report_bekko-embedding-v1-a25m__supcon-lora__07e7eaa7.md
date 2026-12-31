# Experiment Report · bekko-embedding-v1-a25m__supcon-lora__07e7eaa7

- Model: `hotchpotch/bekko-embedding-v1-a25m` · Technique: `lora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6127 | 0.5760 | -0.0367 |
| Accuracy@5 | 0.9762 | 0.9724 | -0.0038 |
| Accuracy@10 | 0.9981 | 0.9986 | +0.0005 |
| MAP | 0.5177 | 0.5233 | +0.0056 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.4375 | -0.3125 |
| Accuracy@5 | 0.8438 | 0.5938 | -0.2500 |
| Accuracy@10 | 0.8750 | 0.6562 | -0.2188 |
| MAP | 0.7505 | 0.4921 | -0.2584 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5637 | 0.5795 | +0.0158 |
| Accuracy@5 | 0.9723 | 0.9718 | -0.0005 |
| Accuracy@10 | 0.9981 | 0.9971 | -0.0010 |
| MAP | 0.5191 | 0.5245 | +0.0055 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.4286 | 0.2143 | -0.2143 |
| Accuracy@5 | 0.5357 | 0.3214 | -0.2143 |
| Accuracy@10 | 0.6071 | 0.3214 | -0.2857 |
| MAP | 0.4776 | 0.2580 | -0.2196 |

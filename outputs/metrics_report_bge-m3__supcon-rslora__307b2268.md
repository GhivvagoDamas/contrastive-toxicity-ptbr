# Experiment Report · bge-m3__supcon-rslora__307b2268

- Model: `BAAI/bge-m3` · Technique: `rslora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6079 | 0.7189 | +0.1110 |
| Accuracy@5 | 0.9714 | 0.9586 | -0.0129 |
| Accuracy@10 | 0.9962 | 0.9857 | -0.0105 |
| MAP | 0.5232 | 0.6786 | +0.1554 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.7500 | 0.1250 | -0.6250 |
| Accuracy@5 | 0.8750 | 0.1562 | -0.7188 |
| Accuracy@10 | 0.8750 | 0.1875 | -0.6875 |
| MAP | 0.7646 | 0.0752 | -0.6895 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.6024 | 0.6721 | +0.0697 |
| Accuracy@5 | 0.9637 | 0.9527 | -0.0110 |
| Accuracy@10 | 0.9976 | 0.9838 | -0.0138 |
| MAP | 0.5233 | 0.6657 | +0.1424 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.3571 | 0.1786 | -0.1786 |
| Accuracy@5 | 0.4643 | 0.1786 | -0.2857 |
| Accuracy@10 | 0.5357 | 0.2143 | -0.3214 |
| MAP | 0.4238 | 0.1837 | -0.2401 |

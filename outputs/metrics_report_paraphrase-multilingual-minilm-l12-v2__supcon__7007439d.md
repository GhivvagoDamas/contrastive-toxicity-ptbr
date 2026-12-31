# Experiment Report · paraphrase-multilingual-minilm-l12-v2__supcon__7007439d

- Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5545 | 0.6980 | +0.1434 |
| Accuracy@5 | 0.9652 | 0.9595 | -0.0057 |
| Accuracy@10 | 0.9976 | 0.9876 | -0.0100 |
| MAP | 0.5136 | 0.6487 | +0.1352 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5625 | 0.0312 | -0.5312 |
| Accuracy@5 | 0.7188 | 0.1250 | -0.5938 |
| Accuracy@10 | 0.7812 | 0.1250 | -0.6562 |
| MAP | 0.6051 | 0.0352 | -0.5699 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5413 | 0.6883 | +0.1470 |
| Accuracy@5 | 0.9613 | 0.9504 | -0.0110 |
| Accuracy@10 | 0.9981 | 0.9780 | -0.0200 |
| MAP | 0.5153 | 0.6576 | +0.1423 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2500 | 0.0000 | -0.2500 |
| Accuracy@5 | 0.3929 | 0.0000 | -0.3929 |
| Accuracy@10 | 0.3929 | 0.0000 | -0.3929 |
| MAP | 0.3133 | 0.0017 | -0.3116 |

# Experiment Report · paraphrase-multilingual-minilm-l12-v2__supcon-rslora__9ce54af3

- Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · Technique: `rslora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5545 | 0.5579 | +0.0033 |
| Accuracy@5 | 0.9652 | 0.9667 | +0.0014 |
| Accuracy@10 | 0.9976 | 0.9962 | -0.0014 |
| MAP | 0.5136 | 0.5143 | +0.0007 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5625 | 0.0625 | -0.5000 |
| Accuracy@5 | 0.7188 | 0.0938 | -0.6250 |
| Accuracy@10 | 0.7812 | 0.0938 | -0.6875 |
| MAP | 0.6051 | 0.0779 | -0.5272 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5413 | 0.5494 | +0.0081 |
| Accuracy@5 | 0.9613 | 0.9680 | +0.0067 |
| Accuracy@10 | 0.9981 | 0.9981 | +0.0000 |
| MAP | 0.5153 | 0.5155 | +0.0003 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2500 | 0.0714 | -0.1786 |
| Accuracy@5 | 0.3929 | 0.0714 | -0.3214 |
| Accuracy@10 | 0.3929 | 0.0714 | -0.3214 |
| MAP | 0.3133 | 0.0732 | -0.2401 |

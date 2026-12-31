# Experiment Report · paraphrase-multilingual-minilm-l12-v2__supcon-lora__51c7b7cf

- Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · Technique: `lora` · LR: `0.0001` · Loss: `supcon` · Pair Scheme: `intent`

## DEV · Class (n_queries=2099)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5545 | 0.5545 | +0.0000 |
| Accuracy@5 | 0.9652 | 0.9667 | +0.0014 |
| Accuracy@10 | 0.9976 | 0.9990 | +0.0014 |
| MAP | 0.5136 | 0.5133 | -0.0003 |

## DEV · Intent (n_queries=32)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5625 | 0.0625 | -0.5000 |
| Accuracy@5 | 0.7188 | 0.1250 | -0.5938 |
| Accuracy@10 | 0.7812 | 0.1562 | -0.6250 |
| MAP | 0.6051 | 0.0848 | -0.5203 |

## TEST · Class (n_queries=2095)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.5413 | 0.5518 | +0.0105 |
| Accuracy@5 | 0.9613 | 0.9652 | +0.0038 |
| Accuracy@10 | 0.9981 | 0.9986 | +0.0005 |
| MAP | 0.5153 | 0.5146 | -0.0006 |

## TEST · Intent (n_queries=28)

| Metric | Baseline | Fine-Tuned | Delta |
|---|---:|---:|---:|
| Accuracy@1 | 0.2500 | 0.0714 | -0.1786 |
| Accuracy@5 | 0.3929 | 0.0714 | -0.3214 |
| Accuracy@10 | 0.3929 | 0.0714 | -0.3214 |
| MAP | 0.3133 | 0.0752 | -0.2382 |

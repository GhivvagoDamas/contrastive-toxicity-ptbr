<div align="center">

# Contrastive Embeddings and Tabular Transformers for Toxicity Detection in Brazilian Portuguese

**SC-FTT: supervised contrastive encoders, centroid-based soft targets, and an FT-Transformer classifier**

[![License: MIT](https://img.shields.io/badge/code-MIT-2ea44f.svg)](LICENSE)
[![Data license: CC BY-SA 4.0](https://img.shields.io/badge/data-CC%20BY--SA%204.0-8a8a8a.svg)](#license)
[![Language](https://img.shields.io/badge/language-pt--BR-009c3b.svg)](#data)
[![Dataset](https://img.shields.io/badge/dataset-ToLD--Br-0072b2.svg)](https://github.com/joaoaleite/ToLD-Br)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-f9ab00.svg?logo=googlecolab&logoColor=white)](#how-to-reproduce-the-experiments)
[![BRACIS 2024](https://img.shields.io/badge/extends-BRACIS%202024-7b4fa3.svg)](https://doi.org/10.1007/978-3-031-79038-6_2)

[Abstract](#abstract) ·
[Pipeline](#pipeline) ·
[Data](#data) ·
[Reproduce](#how-to-reproduce-the-experiments) ·
[Encoders](#list-of-embedding-models) ·
[Results](#results) ·
[Cite](#how-to-cite)

</div>

---

## Abstract

<p align="justify">
Toxicity detection in Brazilian Portuguese requires text representations that separate hostile content from informal language that shares its vocabulary. Supervised contrastive learning can adapt pretrained encoders to this task, but its effect across encoders and the cost of replacing full fine-tuning with low-rank adapters have received little controlled evaluation in this language. Extending a conference study that used fixed embeddings, we present SC-FTT, a pipeline that adapts the encoder contrastively, derives soft targets from distances to class centroids, and classifies the embedding and text metadata with a Feature Tokenizer Transformer. Six encoders and four strategies (full fine-tuning, LoRA, DoRA, and rsLoRA) were compared on ToLD-Br. Relative to the pretrained encoders, full fine-tuning raised mean average precision (MAP) in class-level retrieval for all six, by 0.152 on average. In supplementary runs with three adaptation seeds, it also raised macro-F1 by 0.040, but cross-entropy fine-tuning gave an equivalent macro-F1 on average, with lower MAP. Adapters trained 99.7% fewer parameters, but lost on average 0.044 (LoRA, DoRA) and 0.030 (rsLoRA) in macro-F1. The loss was largest in the two encoders with 384-dimensional embeddings. For the other four, it was small and not significant after correction, although most supplementary intervals favored full fine-tuning, and Brier scores were worse with every adapter. Centroid-derived soft targets did not improve on hard or label-smoothed targets. The selected model reached a macro-F1 of 0.774 and relied almost entirely on words: it classified 76.9% of non-toxic comments with profanity as toxic.
</p>

**Keywords:** Toxicity detection · Supervised contrastive learning · Parameter-efficient fine-tuning · Soft labels · Tabular transformers · Brazilian Portuguese

> [!WARNING]
> The data, notebooks, and figures contain offensive language. They are shared only for research on toxicity and hate speech detection.

---

## Pipeline

```mermaid
flowchart LR
    A["<b>1 · Data</b><br/>ToLD-Br + 154 curated<br/>LLM rewrites"] --> B["<b>2 · Contrastive adaptation</b><br/>6 encoders ×<br/>Full, LoRA, DoRA, rsLoRA"]
    B --> C["<b>3 · Soft targets</b><br/>distances to<br/>class centroids"]
    B --> D["<b>4 · FT-Transformer</b><br/>embedding + 12 metadata<br/>features, KL divergence"]
    C --> D
    D --> E["<b>5 · Evaluation</b><br/>metrics, paired bootstrap,<br/>SHAP, error analysis"]
```

| Stage | Notebook | What it does | Main outputs |
| :---: | :--- | :--- | :--- |
| 1 | [`01_generate_hard_negatives`](SCRIPTS/01_generate_hard_negatives.ipynb) | Generates and curates hard positives and hard negatives with four LLMs | [`told_br_augmented.csv`](outputs/told_br_augmented.csv) |
| 2 | [`02_train_contrastive_embeddings_colab_peft`](SCRIPTS/02_train_contrastive_embeddings_colab_peft.ipynb) | Adapts the encoders with a supervised contrastive loss, one strategy at a time | [`outputs/`](outputs) · [`figures/`](outputs/figures) |
| 3 | [`03_compute_soft_labels_peft`](SCRIPTS/03_compute_soft_labels_peft.ipynb) | Converts distances to class centroids into soft targets | [`stage3_soft_labels/outputs/`](stage3_soft_labels/outputs) |
| 4 | [`04_train_ft_transformer_kl`](SCRIPTS/04_train_ft_transformer_kl.ipynb) | Trains the FT-Transformer with hard, label-smoothed, soft, and mixed targets | [`outputs/ft_transformer/`](outputs/ft_transformer) |
| 5 | [`05_explainability_shap`](SCRIPTS/05_explainability_shap.ipynb) | Explains the selected model with SHAP | [`outputs/explicabilidade/`](outputs/explicabilidade) |
| 5 | [`06_final_consolidation`](SCRIPTS/06_final_consolidation.ipynb) | Consolidates the 24 scenarios, statistical tests, tables, and figures | [`outputs/consolidado/`](outputs/consolidado) |

<details>
<summary><b>Repository structure</b></summary>

```text
contrastive-toxicity-ptbr/
├── SCRIPTS/                      # notebooks 01 to 06 (01 without saved outputs)
│   ├── soft_labels_core.py       # soft-label functions
│   ├── test_soft_labels_core.py  # tests of the soft-label functions
│   ├── test_peft_quick.py        # quick integration test of the adapters
│   └── C_peft_viability_minilm.ipynb   # preliminary adapter test with MiniLM-L12
├── data/
│   └── told_br_binary.csv        # binary ToLD-Br (text, toxic)
├── outputs/
│   ├── told_br_augmented.csv     # repaired originals + approved rewrites
│   ├── metrics_report_*.{json,md}        # one report per encoder and strategy
│   ├── comparativo_modelos_*.{csv,md}    # retrieval metrics per strategy
│   ├── figures/                  # retrieval figures per strategy
│   ├── ft_transformer/           # classification, calibration, and ablation results
│   ├── explicabilidade/          # SHAP values, figures, and error analysis
│   └── consolidado/              # final tables (csv, md, tex) and figures (pdf, png)
└── stage3_soft_labels/outputs/   # soft-target comparisons per strategy
```

The notebooks' instructions and some file names are in Portuguese.

</details>

---

## Data

The experiments use the binary version of [ToLD-Br](https://github.com/joaoaleite/ToLD-Br) (Leite et al., 2020), a corpus of 21,000 Brazilian Portuguese tweets. A tweet is toxic if at least one annotator assigned it to an offensive category.

| File | Content | Rows |
| :--- | :--- | ---: |
| [`data/told_br_binary.csv`](data/told_br_binary.csv) | Binary ToLD-Br, as distributed (`text`, `toxic`) | 21,000 |
| [`outputs/told_br_augmented.csv`](outputs/told_br_augmented.csv) | 20,809 originals after encoding repair and deduplication, plus 154 approved rewrites | 20,963 |

Two curators reviewed the rewrites and approved 108 **hard positives** (toxic content made implicit) and 46 **hard negatives** (benign content with offensive words). A comment and its rewrites always stay in the same partition.

| Stage | Training | Validation | Test |
| :--- | ---: | ---: | ---: |
| Stage 2 (contrastive adaptation) | 16,769 | 2,099 | 2,095 |
| Stages 3 to 5 (targets, classifiers, analysis) | 15,907 | 1,971 | 1,973 |

> [!NOTE]
> Stages 3 to 5 exclude 1,080 original comments whose text was changed by the encoding repair. The exclusion is identical in all 24 scenarios, and classification is evaluated only on original comments. The supplementary experiments described in the article repeat Stages 3 and 4 on the complete partitions (16,647 training, 2,081 validation, and 2,081 test comments).

---

## How to reproduce the experiments

The experiments ran on **Google Colab with a T4 GPU**. The recorded encoder training used `sentence-transformers` 6.3.0.

**1. Get the project**

```bash
git clone https://github.com/GhivvagoDamas/contrastive-toxicity-ptbr.git
```

Copy the folder to your Google Drive as `MyDrive/ASOC2026-BracisExtension`, the path the notebooks expect. To use another location, edit `BASE_DIR` or `PROJECT_DIR` in the first cells.

**2. Install the dependencies**

Each notebook installs what it needs. For a local environment:

```bash
pip install "sentence-transformers==6.3.0" "transformers>=5.12" "datasets>=2.19" "accelerate>=1.1" \
            "peft>=0.13" "pytorch-frame>=0.2.5" shap scikit-learn scipy pandas numpy matplotlib \
            rich python-dotenv ipywidgets
```

**3. Run the notebooks in order, from `02` to `06`**

In notebook 02, choose one strategy at a time (`full`, `lora`, `dora`, `rslora`). Notebook 06 needs no GPU: it reads the results of the previous stages.

> [!IMPORTANT]
> Notebook 01 calls external LLM services and needs your own API keys (`GROQ_API_KEY`, `MARITACA_API_KEY`, `HF_TOKEN`, `GEMINI_API_KEY`). You can skip it, because the curated dataset is already in this repository.

> [!TIP]
> To inspect the results without training anything, open [`outputs/consolidado/relatorio_final.md`](outputs/consolidado/relatorio_final.md) (in Portuguese) or the tables next to it.

<details>
<summary><b>Main training settings</b></summary>

| Component | Settings |
| :--- | :--- |
| Contrastive adaptation | Supervised contrastive loss, temperature 0.07; 1 epoch; batch 32; AdamW, weight decay 0.01; 10% warmup; max. 128 tokens; seed 42 |
| Learning rate | 2×10⁻⁵ (Full), 1×10⁻⁴ (adapters) |
| Adapters | r = 16, α = 32, dropout 0.05 |
| FT-Transformer | 3 layers, 8 heads, 128 channels; AdamW, learning rate 3×10⁻⁴, weight decay 10⁻⁴; batch 256; up to 30 epochs with early stopping; seeds 42, 43, and 44 |

</details>

<details>
<summary><b>What is not in this repository</b></summary>

The following were left out. The notebooks regenerate all of them except the supplementary experiments:

- the 24 adapted encoders and their checkpoints;
- the embedding arrays, FT-Transformer weights, and per-run predictions;
- the per-comment soft-target files (about 770 MB);
- the code and outputs of the supplementary experiments, available from the corresponding author on request;
- the training curves and embedding projections of each run (those of the rsLoRA runs can be seen in the saved outputs of notebook 02).

</details>

---

## List of Embedding Models

| Alias | Model Name | Source | Language Support | Parameters (M) | Output Dim |
| :--- | :--- | :--- | :--- | ---: | ---: |
| MiniLM-L12 | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | HuggingFace | Multilingual | 118 | 384 |
| bekko | [hotchpotch/bekko-embedding-v1-a25m](https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m) | HuggingFace | Multilingual | 123 | 384 |
| BERTimbau base | [neuralmind/bert-base-portuguese-cased](https://huggingface.co/neuralmind/bert-base-portuguese-cased) | HuggingFace | Monolingual | 109 | 768 |
| E5-base | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | HuggingFace | Multilingual | 278 | 768 |
| BERTimbau large | [neuralmind/bert-large-portuguese-cased](https://huggingface.co/neuralmind/bert-large-portuguese-cased) | HuggingFace | Monolingual | 334 | 1,024 |
| BGE-M3 | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | HuggingFace | Multilingual | 568 | 1,024 |

---

## Results

### Embedding space: class-level retrieval (MAP, test set)

| Encoder | Pretrained | Full | LoRA | DoRA | rsLoRA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MiniLM-L12 | 0.515 | **0.658** | 0.515 | 0.515 | 0.516 |
| bekko | 0.519 | **0.643** | 0.525 | 0.525 | 0.615 |
| BERTimbau base | 0.530 | **0.679** | 0.630 | 0.630 | 0.659 |
| E5-base | 0.527 | **0.694** | 0.650 | 0.650 | 0.666 |
| BERTimbau large | 0.534 | **0.691** | 0.655 | 0.645 | 0.665 |
| BGE-M3 | 0.523 | **0.695** | 0.649 | 0.650 | 0.666 |
| *Mean* | 0.525 | **0.677** | 0.604 | 0.603 | 0.631 |

<div align="center">
<img src="outputs/consolidado/fig2_ganho_contrastivo.png" alt="MAP before and after contrastive tuning for six encoders under Full, LoRA, DoRA, and rsLoRA" width="95%">
<br><sub><b>MAP before and after contrastive adaptation, by strategy.</b></sub>
</div>

### Classification: macro-F1 of the FT-Transformer

Mixed target, 1,973 original test comments, mean of three seeds. The highest value of each row is in bold, which marks no statistical difference.

| Encoder | Full | LoRA | DoRA | rsLoRA |
| :--- | :---: | :---: | :---: | :---: |
| MiniLM-L12 | **0.763** | 0.650 | 0.647 | 0.648 |
| bekko | **0.757** | 0.669 | 0.677 | 0.724 |
| BERTimbau base | **0.768** | 0.745 | 0.750 | 0.762 |
| E5-base | **0.766** | 0.748 | 0.750 | 0.757 |
| BERTimbau large | **0.769** | **0.769** | 0.756 | 0.766 |
| BGE-M3 | **0.774** | 0.750 | 0.752 | 0.760 |
| *Mean* | **0.766** | 0.722 | 0.722 | 0.736 |

<div align="center">
<img src="outputs/consolidado/fig3_peft_vs_full.png" alt="Macro-F1 differences between strategies, by encoder and on average, with confidence intervals" width="95%">
<br><sub><b>Macro-F1 differences between strategies, with confidence intervals.</b> The gray band marks ±0.01.</sub>
</div>

### Cost of each strategy

| Strategy | Trained parameters vs. Full | Training time vs. Full | Mean Δ macro-F1 |
| :--- | :---: | :---: | :---: |
| LoRA | −99.7% | 0.23× | −0.044 |
| DoRA | −99.7% | 0.32× | −0.044 |
| rsLoRA | −99.7% | 0.24× | −0.030 |

Training time includes writing checkpoints to disk, which is slower for full fine-tuning. In the supplementary runs, which saved only the best weights, the ratios were 0.49× (LoRA), 0.67× (DoRA), and 0.48× (rsLoRA).

### Selected model

The configuration with the highest **validation** macro-F1 (0.785) was BERTimbau large with full fine-tuning and the soft target. On the test set:

| Macro-F1 | ROC-AUC | Brier | ECE | ECE after temperature scaling |
| :---: | :---: | :---: | :---: | :---: |
| 0.774 | 0.869 | 0.153 | 0.070 | 0.047 |

All results by scenario are in the [master table](outputs/consolidado/tabela_mestra.md).

### Supplementary experiments

These experiments use the complete partitions and three adaptation seeds (42, 43, and 44). Values are means over the six encoders. Brackets are 95% bootstrap intervals, not adjusted for multiple comparisons.

**Training objective** (full fine-tuning, FT-Transformer with the hard target)

| Encoder state | MAP | Macro-F1 |
| :--- | :---: | :---: |
| Pretrained | 0.525 | 0.721 |
| Cross-entropy fine-tuning | 0.627 | 0.762 |
| Supervised contrastive fine-tuning | 0.676 | 0.761 |

The macro-F1 difference between the contrastive and cross-entropy objectives was −0.001 [−0.005, +0.003], within the ±0.01 margin.

**Adaptation strategy** (mixed target)

| Strategy | Macro-F1 | Difference from Full |
| :--- | :---: | :---: |
| Full | 0.762 | |
| LoRA | 0.723 | −0.039 [−0.048, −0.030] |
| DoRA | 0.722 | −0.039 [−0.048, −0.031] |
| rsLoRA | 0.735 | −0.027 [−0.033, −0.020] |

The code and outputs of these experiments are not in this repository. They are available from the corresponding author on request.

---

## Conclusion Key Points

- **Contrastive adaptation changes the space.** Full fine-tuning raised MAP for all six encoders, by 0.152 on average.
- **The classification gain comes from adapting the encoder.** Cross-entropy fine-tuning gave an equivalent macro-F1 on average. The contrastive loss gave a higher MAP in all six encoders, by 0.048 on average.
- **Adapters are cheap, and they cost quality.** The average macro-F1 loss was 0.030 to 0.044, largest in the two 384-dimensional encoders. Brier scores were worse with every adapter.
- **Geometric soft targets brought no gain** over hard or label-smoothed targets.
- **Profanity drives the errors.** The selected model classified 76.9% of non-toxic comments with profanity as toxic, against 8.7% of those without it.

### Limitations

- In the main experiments, each encoder was adapted once per strategy (seed 42) and only the classifiers used three seeds. The supplementary experiments add two adaptation seeds, which gives only a rough estimate of the variation.
- Cross-entropy was compared only with contrastive full fine-tuning, and the learning rate was not tuned for either objective.
- Learning rate, rank, and number of epochs were not tuned per encoder.
- The effect of the curated rewrites was not measured.
- The model is a research artifact. Its errors on profanity make it unsuitable for moderation without human review.

---

## Relation to the BRACIS 2024 paper

This work extends [*A Transformer-Based Tabular Approach to Detect Toxic Comments*](https://doi.org/10.1007/978-3-031-79038-6_2) (BRACIS 2024), which classified fixed embeddings with an FT-Transformer. Its code is in [Tabular-Transformer-Toxic2024](https://github.com/GhivvagoDamas/Tabular-Transformer-Toxic2024). The extension adds contrastive adaptation of the encoders, the comparison of full fine-tuning with adapters, soft targets, text metadata, calibration metrics, and SHAP explanations. Supplementary experiments compare the contrastive objective with cross-entropy and repeat the adaptation with three seeds.

## Authors

| Author | Affiliation | ORCID |
| :--- | :--- | :--- |
| Ghivvago Damas | University of São Paulo (ICMC/USP) | [0000-0001-5466-6607](https://orcid.org/0000-0001-5466-6607) |
| Avelar Rodrigues de Sousa | University of São Paulo (ICMC/USP) | [0009-0008-7433-8262](https://orcid.org/0009-0008-7433-8262) |
| Rafael Torres Anchiêta | Federal Institute of Maranhão (IFMA) | [0000-0003-4209-9013](https://orcid.org/0000-0003-4209-9013) |
| Raimundo Santos Moura | Federal University of Piauí (UFPI) | [0000-0002-1558-3830](https://orcid.org/0000-0002-1558-3830) |
| Vinicius Ponte Machado | Federal University of Piauí (UFPI) | [0000-0003-3391-8443](https://orcid.org/0000-0003-3391-8443) |

## How to cite

The article that describes this work has not been published yet. Until then, please cite this repository and the BRACIS 2024 paper:

```bibtex
@misc{damas2026contrastive,
  title        = {Contrastive Embeddings and Tabular Transformers for Toxicity Detection in Brazilian Portuguese},
  author       = {Damas, Ghivvago and Sousa, Avelar Rodrigues de and Anchi{\^e}ta, Rafael Torres and Moura, Raimundo Santos and Machado, Vinicius Ponte},
  year         = {2026},
  howpublished = {\url{https://github.com/GhivvagoDamas/contrastive-toxicity-ptbr}},
  note         = {Code, data, and results}
}

@inproceedings{damas2024transformer,
  title        = {A Transformer-Based Tabular Approach to Detect Toxic Comments},
  author       = {Damas, Ghivvago and Torres Anchi{\^e}ta, Rafael and Santos Moura, Raimundo and Ponte Machado, Vinicius},
  booktitle    = {Brazilian Conference on Intelligent Systems},
  pages        = {18--30},
  year         = {2024},
  organization = {Springer},
  doi          = {10.1007/978-3-031-79038-6_2}
}
```

If you use the data, please also cite ToLD-Br:

```bibtex
@inproceedings{leite2020toxic,
  title     = {Toxic Language Detection in Social Media for {B}razilian {P}ortuguese: New Dataset and Multilingual Analysis},
  author    = {Leite, Jo{\~a}o Augusto and Silva, Diego and Bontcheva, Kalina and Scarton, Carolina},
  booktitle = {Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing},
  pages     = {914--924},
  year      = {2020}
}
```

## License

The code is released under the [MIT License](LICENSE). ToLD-Br is licensed by its authors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). That license also applies to the dataset copy in `data/` and to the material derived from it in this repository, including `outputs/told_br_augmented.csv`.

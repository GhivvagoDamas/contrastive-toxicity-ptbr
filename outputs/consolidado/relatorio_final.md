# Consolidação dos resultados

Gerado em 28/12/2026 15:44 pelo notebook 06. Cobertura: **24 de 24 cenários** completos.

Os nomes seguem os do artigo: *hard* = rótulo rígido, *mixed* = alvo misto, *centroid* = centroide. As comparações são sempre A − B.

## Melhor modelo

**BERTimbau large com Full, alvo soft** (macro-F1 de 0.785 na validação). No teste clean: macro-F1 0.774, AUC 0.869, Brier 0.153, ECE 0.070 (0.047 após temperature scaling). Fica em 2º de 96 no teste. Com o mesmo embedding, a regressão logística obtém 0.774 e o centroide 0.772.

## P1. O ajuste contrastivo melhora os embeddings?

- **Full**: MAP sobe em 6 de 6 modelos; variação média de +0.152 (de +0.124 a +0.172).
- **LoRA**: MAP sobe em 5 de 6 modelos; variação média de +0.079 (de -0.001 a +0.126).
- **DoRA**: MAP sobe em 5 de 6 modelos; variação média de +0.078 (de -0.001 a +0.127).
- **rsLoRA**: MAP sobe em 6 de 6 modelos; variação média de +0.106 (de +0.000 a +0.142).

Estimativas pontuais, com uma semente e sem teste estatístico.

| Model | Technique | MAP base | MAP tuned | ΔMAP | Acc@1 base | Acc@1 tuned | ΔAcc@1 |
|---|---|---|---|---|---|---|---|
| BGE-M3 | Full | 0.523 | 0.695 | +0.172 | 0.602 | 0.712 | +0.110 |
| BERTimbau large | Full | 0.534 | 0.691 | +0.157 | 0.621 | 0.710 | +0.089 |
| BERTimbau base | Full | 0.530 | 0.679 | +0.149 | 0.625 | 0.690 | +0.065 |
| E5-base | Full | 0.527 | 0.694 | +0.167 | 0.601 | 0.718 | +0.117 |
| bekko | Full | 0.519 | 0.643 | +0.124 | 0.564 | 0.677 | +0.113 |
| MiniLM-L12 | Full | 0.515 | 0.658 | +0.142 | 0.541 | 0.688 | +0.147 |
| BERTimbau large | LoRA | 0.534 | 0.655 | +0.121 | 0.621 | 0.684 | +0.063 |
| BGE-M3 | LoRA | 0.523 | 0.649 | +0.126 | 0.602 | 0.659 | +0.057 |
| E5-base | LoRA | 0.527 | 0.650 | +0.123 | 0.601 | 0.697 | +0.096 |
| BERTimbau base | LoRA | 0.530 | 0.630 | +0.099 | 0.625 | 0.666 | +0.041 |
| bekko | LoRA | 0.519 | 0.525 | +0.005 | 0.564 | 0.579 | +0.016 |
| MiniLM-L12 | LoRA | 0.515 | 0.515 | -0.001 | 0.541 | 0.552 | +0.011 |
| BGE-M3 | DoRA | 0.523 | 0.650 | +0.127 | 0.602 | 0.665 | +0.063 |
| BERTimbau large | DoRA | 0.534 | 0.645 | +0.111 | 0.621 | 0.669 | +0.048 |
| E5-base | DoRA | 0.527 | 0.650 | +0.123 | 0.601 | 0.696 | +0.095 |
| BERTimbau base | DoRA | 0.530 | 0.630 | +0.100 | 0.625 | 0.677 | +0.052 |
| bekko | DoRA | 0.519 | 0.525 | +0.006 | 0.564 | 0.577 | +0.013 |
| MiniLM-L12 | DoRA | 0.515 | 0.515 | -0.001 | 0.541 | 0.553 | +0.011 |
| BGE-M3 | rsLoRA | 0.523 | 0.666 | +0.142 | 0.602 | 0.672 | +0.070 |
| BERTimbau large | rsLoRA | 0.534 | 0.665 | +0.131 | 0.621 | 0.684 | +0.063 |
| BERTimbau base | rsLoRA | 0.530 | 0.659 | +0.129 | 0.625 | 0.682 | +0.057 |
| E5-base | rsLoRA | 0.527 | 0.666 | +0.139 | 0.601 | 0.712 | +0.110 |
| bekko | rsLoRA | 0.519 | 0.615 | +0.096 | 0.564 | 0.647 | +0.084 |
| MiniLM-L12 | rsLoRA | 0.515 | 0.516 | +0.000 | 0.541 | 0.549 | +0.008 |

## P2. PEFT chega perto do full fine-tuning?

Alvo mixed, margem de não inferioridade de 0.01 em macro-F1.

- **LoRA − Full**: ΔMacro-F1 = -0.044 (IC 95% -0.053 a -0.035; p de Holm = 0.006; mesma direção em 6 de 6). Veredito: inferior.
- **DoRA − Full**: ΔMacro-F1 = -0.044 (IC 95% -0.053 a -0.035; p de Holm = 0.006; mesma direção em 6 de 6). Veredito: inferior.
- **rsLoRA − Full**: ΔMacro-F1 = -0.030 (IC 95% -0.037 a -0.023; p de Holm = 0.006; mesma direção em 6 de 6). Veredito: inferior.
- **DoRA − LoRA**: ΔMacro-F1 = +0.000 (IC 95% -0.003 a +0.003; p de Holm = 1.000; mesma direção em 4 de 6). Veredito: equivalente.
- **rsLoRA − LoRA**: ΔMacro-F1 = +0.014 (IC 95% +0.009 a +0.021; p de Holm = 0.006; mesma direção em 4 de 6). Veredito: superior.
- **rsLoRA − DoRA**: ΔMacro-F1 = +0.014 (IC 95% +0.008 a +0.021; p de Holm = 0.006; mesma direção em 6 de 6). Veredito: superior.

Sensibilidade ao alvo de treino: DoRA − Full, mesmo veredito em todos os alvos; LoRA − Full, mesmo veredito em todos os alvos; rsLoRA − Full, mesmo veredito em todos os alvos.

| Comparison (A − B) | Same direction | ΔMacro-F1 | ΔBrier | ΔECE_ts | Verdict (F1) |
|---|---|---|---|---|---|
| LoRA − Full | 6/6 | -0.044 [-0.053; -0.035]* | +0.025 [+0.021; +0.029]* | +0.002 [-0.005; +0.008] | inferior |
| DoRA − Full | 6/6 | -0.044 [-0.053; -0.035]* | +0.025 [+0.021; +0.029]* | -0.003 [-0.009; +0.004] | inferior |
| rsLoRA − Full | 6/6 | -0.030 [-0.037; -0.023]* | +0.017 [+0.015; +0.020]* | -0.000 [-0.006; +0.006] | inferior |
| DoRA − LoRA | 4/6 | +0.000 [-0.003; +0.003] | +0.000 [-0.000; +0.001] | -0.005 [-0.008; -0.001] | equivalent |
| rsLoRA − LoRA | 4/6 | +0.014 [+0.009; +0.021]* | -0.008 [-0.010; -0.006]* | -0.002 [-0.007; +0.003] | superior |
| rsLoRA − DoRA | 6/6 | +0.014 [+0.008; +0.021]* | -0.008 [-0.010; -0.006]* | +0.002 [-0.003; +0.008] | superior |

Por modelo:

| Comparison (A − B) | Model | ΔMacro-F1 | ΔBrier | ΔECE_ts | Verdict (F1) |
|---|---|---|---|---|---|
| LoRA − Full | MiniLM-L12 | -0.113 [-0.133; -0.094]* | +0.051 [+0.044; +0.058]* | -0.009 [-0.022; +0.009] | inferior |
| LoRA − Full | bekko | -0.088 [-0.108; -0.069]* | +0.044 [+0.037; +0.051]* | +0.017 [-0.002; +0.027] | inferior |
| LoRA − Full | BERTimbau base | -0.023 [-0.040; -0.008] | +0.020 [+0.013; +0.027]* | +0.005 [-0.010; +0.020] | inconclusive |
| LoRA − Full | BERTimbau large | -0.000 [-0.012; +0.011] | +0.008 [+0.004; +0.012]* | -0.012 [-0.020; +0.002] | inconclusive |
| LoRA − Full | E5-base | -0.018 [-0.032; -0.004] | +0.017 [+0.012; +0.022]* | +0.027 [+0.010; +0.037] | inconclusive |
| LoRA − Full | BGE-M3 | -0.024 [-0.038; -0.010] | +0.011 [+0.006; +0.016]* | -0.016 [-0.030; +0.003] | inconclusive |
| DoRA − Full | MiniLM-L12 | -0.116 [-0.135; -0.097]* | +0.055 [+0.048; +0.063]* | -0.001 [-0.015; +0.011] | inferior |
| DoRA − Full | bekko | -0.080 [-0.100; -0.060]* | +0.042 [+0.035; +0.049]* | +0.008 [-0.010; +0.023] | inferior |
| DoRA − Full | BERTimbau base | -0.018 [-0.036; -0.002] | +0.021 [+0.014; +0.028]* | +0.008 [-0.010; +0.023] | inconclusive |
| DoRA − Full | BERTimbau large | -0.014 [-0.027; +0.000] | +0.011 [+0.006; +0.016]* | -0.014 [-0.027; +0.005] | inconclusive |
| DoRA − Full | E5-base | -0.016 [-0.030; -0.003] | +0.013 [+0.008; +0.018]* | -0.007 [-0.017; +0.007] | inconclusive |
| DoRA − Full | BGE-M3 | -0.022 [-0.037; -0.007] | +0.011 [+0.005; +0.016]* | -0.009 [-0.024; +0.008] | inconclusive |
| rsLoRA − Full | MiniLM-L12 | -0.115 [-0.135; -0.095]* | +0.057 [+0.050; +0.064]* | -0.006 [-0.016; +0.008] | inferior |
| rsLoRA − Full | bekko | -0.033 [-0.047; -0.019]* | +0.018 [+0.013; +0.022]* | +0.035 [+0.008; +0.045] | inferior |
| rsLoRA − Full | BERTimbau base | -0.006 [-0.019; +0.006] | +0.007 [+0.002; +0.011]* | +0.002 [-0.011; +0.015] | inconclusive |
| rsLoRA − Full | BERTimbau large | -0.003 [-0.014; +0.007] | +0.006 [+0.002; +0.010]* | -0.016 [-0.026; -0.001] | inconclusive |
| rsLoRA − Full | E5-base | -0.009 [-0.022; +0.003] | +0.008 [+0.004; +0.012]* | -0.010 [-0.018; +0.007] | inconclusive |
| rsLoRA − Full | BGE-M3 | -0.013 [-0.025; -0.001] | +0.009 [+0.004; +0.014]* | -0.007 [-0.019; +0.008] | inconclusive |
| DoRA − LoRA | MiniLM-L12 | -0.003 [-0.010; +0.003] | +0.004 [+0.003; +0.005]* | +0.008 [-0.006; +0.016] | equivalent |
| DoRA − LoRA | bekko | +0.008 [+0.003; +0.014] | -0.002 [-0.003; -0.002]* | -0.008 [-0.014; +0.001] | non-inferior |
| DoRA − LoRA | BERTimbau base | +0.005 [-0.000; +0.010] | +0.001 [-0.000; +0.002] | +0.003 [-0.006; +0.010] | non-inferior |
| DoRA − LoRA | BERTimbau large | -0.013 [-0.024; -0.003] | +0.003 [+0.000; +0.006] | -0.002 [-0.016; +0.012] | inconclusive |
| DoRA − LoRA | E5-base | +0.001 [-0.006; +0.008] | -0.004 [-0.006; -0.002]* | -0.034 [-0.041; -0.017]* | equivalent |
| DoRA − LoRA | BGE-M3 | +0.002 [-0.001; +0.006] | -0.000 [-0.001; +0.001] | +0.006 [-0.001; +0.013] | equivalent |
| rsLoRA − LoRA | MiniLM-L12 | -0.002 [-0.013; +0.009] | +0.006 [+0.003; +0.008]* | +0.003 [-0.014; +0.021] | inconclusive |
| rsLoRA − LoRA | bekko | +0.055 [+0.035; +0.074]* | -0.027 [-0.033; -0.020]* | +0.018 [-0.000; +0.028] | superior |
| rsLoRA − LoRA | BERTimbau base | +0.017 [+0.006; +0.029] | -0.013 [-0.018; -0.009]* | -0.003 [-0.014; +0.007] | non-inferior |
| rsLoRA − LoRA | BERTimbau large | -0.003 [-0.012; +0.006] | -0.002 [-0.005; +0.001] | -0.004 [-0.016; +0.007] | inconclusive |
| rsLoRA − LoRA | E5-base | +0.008 [-0.002; +0.019] | -0.010 [-0.013; -0.006]* | -0.037 [-0.043; -0.015]* | non-inferior |
| rsLoRA − LoRA | BGE-M3 | +0.011 [+0.000; +0.022] | -0.002 [-0.005; +0.002] | +0.009 [-0.006; +0.024] | non-inferior |
| rsLoRA − DoRA | MiniLM-L12 | +0.001 [-0.008; +0.010] | +0.002 [-0.000; +0.003] | -0.005 [-0.015; +0.009] | non-inferior |
| rsLoRA − DoRA | bekko | +0.047 [+0.027; +0.066]* | -0.024 [-0.031; -0.018]* | +0.027 [+0.007; +0.033] | superior |
| rsLoRA − DoRA | BERTimbau base | +0.012 [+0.001; +0.024] | -0.014 [-0.019; -0.009]* | -0.005 [-0.017; +0.006] | non-inferior |
| rsLoRA − DoRA | BERTimbau large | +0.010 [-0.001; +0.022] | -0.005 [-0.008; -0.002]* | -0.001 [-0.015; +0.010] | non-inferior |
| rsLoRA − DoRA | E5-base | +0.007 [-0.001; +0.016] | -0.005 [-0.008; -0.003]* | -0.003 [-0.011; +0.010] | non-inferior |
| rsLoRA − DoRA | BGE-M3 | +0.009 [-0.002; +0.020] | -0.001 [-0.005; +0.002] | +0.003 [-0.012; +0.018] | non-inferior |

## P3. Soft labels ajudam?

- O alvo **soft**, contra rígido e label smoothing: em macro-F1, perde dos dois; em Brier, perde dos dois; em ECE após temperature scaling, não supera os dois de forma consistente.
- O alvo **mixed**, contra rígido e label smoothing: em macro-F1, não supera os dois de forma consistente; em Brier, não supera os dois de forma consistente; em ECE após temperature scaling, não supera os dois de forma consistente.
- **soft − hard**: ΔMacro-F1 = -0.005 (IC 95% -0.007 a -0.002; p de Holm = 0.018; mesma direção em 11 de 24). Veredito: inferior, dentro da margem.
- **soft − label smoothing**: ΔMacro-F1 = -0.004 (IC 95% -0.007 a -0.002; p de Holm = 0.020; mesma direção em 13 de 24). Veredito: inferior, dentro da margem.
- **soft − centroid**: ΔMacro-F1 = -0.000 (IC 95% -0.002 a +0.001; p de Holm = 0.946; mesma direção em 6 de 24). Veredito: equivalente.
- **mixed − hard**: ΔMacro-F1 = -0.001 (IC 95% -0.003 a +0.000; p de Holm = 0.524; mesma direção em 11 de 24). Veredito: equivalente.
- **mixed − label smoothing**: ΔMacro-F1 = -0.001 (IC 95% -0.002 a +0.001; p de Holm = 0.702; mesma direção em 10 de 24). Veredito: equivalente.
- **label smoothing − hard**: ΔMacro-F1 = -0.000 (IC 95% -0.001 a +0.001; p de Holm = 0.946; mesma direção em 12 de 24). Veredito: equivalente.

| Target | Scenarios | Macro-F1 | AUC | Brier | ECE | ECE_ts |
|---|---|---|---|---|---|---|
| Centroid (ref.) | 24 | 0.733 | 0.813 | 0.177 | 0.052 | 0.042 |
| Logistic regression (ref.) | 24 | 0.736 | **0.825** | **0.170** | **0.043** | **0.036** |
| FT · hard | 24 | **0.738** | 0.822 | 0.172 | 0.049 | 0.040 |
| FT · label smoothing | 24 | 0.737 | 0.823 | 0.171 | 0.045 | 0.040 |
| FT · soft | 24 | 0.733 | 0.812 | 0.176 | 0.051 | 0.043 |
| FT · mixed | 24 | 0.736 | 0.821 | 0.172 | **0.043** | 0.041 |

| Comparison (A − B) | Same direction | ΔMacro-F1 | ΔBrier | ΔECE_ts | Verdict (F1) |
|---|---|---|---|---|---|
| soft − hard | 11/24 | -0.005 [-0.007; -0.002]* | +0.004 [+0.003; +0.005]* | +0.003 [-0.002; +0.007] | inferior, within margin |
| soft − label smoothing | 13/24 | -0.004 [-0.007; -0.002]* | +0.005 [+0.004; +0.006]* | +0.002 [-0.002; +0.006] | inferior, within margin |
| soft − centroid | 6/24 | -0.000 [-0.002; +0.001] | -0.000 [-0.000; +0.000] | +0.000 [-0.002; +0.002] | equivalent |
| mixed − hard | 11/24 | -0.001 [-0.003; +0.000] | -0.001 [-0.001; +0.000] | +0.001 [-0.002; +0.003] | equivalent |
| mixed − label smoothing | 10/24 | -0.001 [-0.002; +0.001] | +0.001 [+0.000; +0.001]* | +0.000 [-0.002; +0.002] | equivalent |
| label smoothing − hard | 12/24 | -0.000 [-0.001; +0.001] | -0.001 [-0.002; -0.001]* | +0.001 [-0.001; +0.003] | equivalent |

Referência: a regressão logística tem macro-F1 médio de 0.736, contra 0.738 do melhor alvo do FT-Transformer (hard). Esta diferença não foi testada.

## P4. Custo e desempenho

- **LoRA**: treina 99.7% menos parâmetros que o full, em 0.23× o tempo, com ΔMacro-F1 médio de -0.044 (6 modelos).
- **DoRA**: treina 99.7% menos parâmetros que o full, em 0.32× o tempo, com ΔMacro-F1 médio de -0.044 (6 modelos).
- **rsLoRA**: treina 99.7% menos parâmetros que o full, em 0.24× o tempo, com ΔMacro-F1 médio de -0.030 (6 modelos).

O tempo só é comparável se todos os treinos usaram a mesma GPU.

| Model | Technique | Trainable (M) | % of model | Parameter reduction (%) | Time / full | Macro-F1 | Δ vs. full |
|---|---|---|---|---|---|---|---|
| MiniLM-L12 | Full | 117.65 | 100.00 | 0.0 | 1.00 | 0.763 | +0.000 |
| bekko | Full | 123.23 | 100.00 | 0.0 | 1.00 | 0.757 | +0.000 |
| BERTimbau base | Full | 108.92 | 100.00 | 0.0 | 1.00 | 0.768 | +0.000 |
| BERTimbau large | Full | 334.40 | 100.00 | 0.0 | 1.00 | 0.769 | +0.000 |
| E5-base | Full | 278.04 | 100.00 | 0.0 | 1.00 | 0.766 | +0.000 |
| BGE-M3 | Full | 567.75 | 100.00 | 0.0 | 1.00 | 0.774 | +0.000 |
| MiniLM-L12 | LoRA | 0.29 | 0.25 | 99.7 | 0.18 | 0.650 | -0.113 |
| bekko | LoRA | 0.32 | 0.26 | 99.7 | 0.23 | 0.669 | -0.088 |
| BERTimbau base | LoRA | 0.59 | 0.54 | 99.5 | 0.36 | 0.745 | -0.023 |
| BERTimbau large | LoRA | 1.57 | 0.47 | 99.5 | 0.26 | 0.769 | -0.000 |
| E5-base | LoRA | 0.59 | 0.21 | 99.8 | 0.21 | 0.748 | -0.018 |
| BGE-M3 | LoRA | 1.57 | 0.28 | 99.7 | 0.17 | 0.750 | -0.024 |
| MiniLM-L12 | DoRA | 0.30 | 0.26 | 99.7 | 0.26 | 0.647 | -0.116 |
| bekko | DoRA | 0.33 | 0.27 | 99.7 | 0.30 | 0.677 | -0.080 |
| BERTimbau base | DoRA | 0.61 | 0.56 | 99.4 | 0.49 | 0.750 | -0.018 |
| BERTimbau large | DoRA | 1.62 | 0.49 | 99.5 | 0.34 | 0.756 | -0.014 |
| E5-base | DoRA | 0.61 | 0.22 | 99.8 | 0.29 | 0.750 | -0.016 |
| BGE-M3 | DoRA | 1.62 | 0.29 | 99.7 | 0.23 | 0.752 | -0.022 |
| MiniLM-L12 | rsLoRA | 0.29 | 0.25 | 99.7 | 0.21 | 0.648 | -0.115 |
| bekko | rsLoRA | 0.32 | 0.26 | 99.7 | 0.23 | 0.724 | -0.033 |
| BERTimbau base | rsLoRA | 0.59 | 0.54 | 99.5 | 0.36 | 0.762 | -0.006 |
| BERTimbau large | rsLoRA | 1.57 | 0.47 | 99.5 | 0.26 | 0.766 | -0.003 |
| E5-base | rsLoRA | 0.59 | 0.21 | 99.8 | 0.21 | 0.757 | -0.009 |
| BGE-M3 | rsLoRA | 1.57 | 0.28 | 99.7 | 0.17 | 0.760 | -0.013 |

MAP do embedding e macro-F1 final: correlação de Spearman de 0.90 em 24 cenários (descritiva).


## P5. O que pesa na decisão

SHAP em 200 exemplos de teste. Participação na importância total: text 99%, metadata 1%.
Maiores contribuições: text (23.0 p.p.); length (characters) (0.1 p.p.); mentions (@) (0.1 p.p.); number of words (0.1 p.p.); hashtags (0.0 p.p.).
SHAP descreve o modelo, não a causa da toxicidade.

Soma do |SHAP| médio por tipo de caso, em pontos percentuais de P(tóxico). Um texto pode estar em mais de um caso.

| Case | texts | metadata | text |
|---|---|---|---|
| high entropy | 20 | 0.4 | 6.7 |
| random sample | 200 | 0.3 | 23.0 |
| false negative | 19 | 0.4 | 15.7 |
| false positive | 22 | 0.3 | 16.4 |
| true negative | 77 | 0.3 | 24.6 |
| true positive | 82 | 0.3 | 24.8 |

## Tabela-mestra

| Model | Technique | Trainable (M) | Minutes | MAP | T | Macro-F1 | AUC | Brier | ECE | ECE_ts |
|---|---|---|---|---|---|---|---|---|---|---|
| MiniLM-L12 | Full | 117.65 | 3.9 | 0.658 | 0.02 | 0.763 ± 0.007 | 0.841 ± 0.001 | 0.162 ± 0.001 | 0.042 ± 0.004 | 0.042 ± 0.005 |
| bekko | Full | 123.23 | 4.0 | 0.643 | 0.02 | 0.757 ± 0.002 | 0.839 ± 0.000 | 0.163 ± 0.000 | **0.019 ± 0.002** | **0.020 ± 0.001** |
| BERTimbau base | Full | 108.92 | 3.9 | 0.679 | 0.05 | 0.768 ± 0.001 | 0.864 ± 0.000 | 0.152 ± 0.000 | 0.046 ± 0.008 | 0.044 ± 0.013 |
| BERTimbau large | Full | 334.40 | 14.5 | 0.691 | 0.05 | 0.769 ± 0.000 | **0.871 ± 0.001** | **0.148 ± 0.001** | 0.054 ± 0.007 | 0.047 ± 0.003 |
| E5-base | Full | 278.04 | 6.3 | 0.694 | 0.05 | 0.766 ± 0.001 | 0.860 ± 0.000 | 0.153 ± 0.001 | 0.041 ± 0.014 | 0.045 ± 0.008 |
| BGE-M3 | Full | 567.75 | 19.6 | **0.695** | 0.05 | **0.774 ± 0.002** | 0.864 ± 0.000 | 0.151 ± 0.001 | 0.041 ± 0.006 | 0.047 ± 0.007 |
| MiniLM-L12 | LoRA | 0.29 | 0.7 | 0.515 | 0.0003125 | 0.650 ± 0.011 | 0.717 ± 0.009 | 0.213 ± 0.003 | 0.035 ± 0.006 | 0.033 ± 0.008 |
| bekko | LoRA | 0.32 | 0.9 | 0.525 | 0.00125 | 0.669 ± 0.007 | 0.740 ± 0.008 | 0.207 ± 0.005 | 0.040 ± 0.020 | 0.037 ± 0.021 |
| BERTimbau base | LoRA | 0.59 | 1.4 | 0.630 | 0.02 | 0.745 ± 0.001 | 0.827 ± 0.004 | 0.172 ± 0.004 | 0.048 ± 0.024 | 0.049 ± 0.024 |
| BERTimbau large | LoRA | 1.57 | 3.8 | 0.655 | 0.02 | 0.769 ± 0.003 | 0.855 ± 0.001 | 0.156 ± 0.000 | 0.035 ± 0.007 | 0.035 ± 0.007 |
| E5-base | LoRA | 0.59 | 1.3 | 0.650 | 0.02 | 0.748 ± 0.003 | 0.835 ± 0.004 | 0.170 ± 0.002 | 0.073 ± 0.015 | 0.072 ± 0.014 |
| BGE-M3 | LoRA | 1.57 | 3.4 | 0.649 | 0.02 | 0.750 ± 0.001 | 0.841 ± 0.001 | 0.162 ± 0.001 | 0.032 ± 0.006 | 0.032 ± 0.003 |
| MiniLM-L12 | DoRA | 0.30 | 1.0 | 0.515 | 0.0003125 | 0.647 ± 0.011 | 0.709 ± 0.016 | 0.217 ± 0.004 | 0.048 ± 0.010 | 0.041 ± 0.004 |
| bekko | DoRA | 0.33 | 1.2 | 0.525 | 0.00125 | 0.677 ± 0.004 | 0.745 ± 0.006 | 0.205 ± 0.001 | 0.032 ± 0.010 | 0.028 ± 0.008 |
| BERTimbau base | DoRA | 0.61 | 1.9 | 0.630 | 0.02 | 0.750 ± 0.005 | 0.826 ± 0.005 | 0.173 ± 0.003 | 0.054 ± 0.015 | 0.051 ± 0.018 |
| BERTimbau large | DoRA | 1.62 | 5.0 | 0.645 | 0.02 | 0.756 ± 0.002 | 0.849 ± 0.001 | 0.159 ± 0.000 | 0.033 ± 0.005 | 0.032 ± 0.005 |
| E5-base | DoRA | 0.61 | 1.8 | 0.650 | 0.02 | 0.750 ± 0.003 | 0.836 ± 0.001 | 0.166 ± 0.002 | 0.041 ± 0.008 | 0.038 ± 0.005 |
| BGE-M3 | DoRA | 1.62 | 4.5 | 0.650 | 0.02 | 0.752 ± 0.001 | 0.843 ± 0.002 | 0.162 ± 0.001 | 0.040 ± 0.009 | 0.038 ± 0.006 |
| MiniLM-L12 | rsLoRA | 0.29 | 0.8 | 0.516 | 0.00015625 | 0.648 ± 0.014 | 0.712 ± 0.012 | 0.219 ± 0.004 | 0.050 ± 0.001 | 0.036 ± 0.014 |
| bekko | rsLoRA | 0.32 | 0.9 | 0.615 | 0.02 | 0.724 ± 0.004 | 0.810 ± 0.001 | 0.181 ± 0.001 | 0.055 ± 0.008 | 0.055 ± 0.011 |
| BERTimbau base | rsLoRA | 0.59 | 1.4 | 0.659 | 0.02 | 0.762 ± 0.003 | 0.852 ± 0.000 | 0.159 ± 0.002 | 0.051 ± 0.010 | 0.046 ± 0.015 |
| BERTimbau large | rsLoRA | 1.57 | 3.7 | 0.665 | 0.02 | 0.766 ± 0.001 | 0.860 ± 0.000 | 0.154 ± 0.001 | 0.039 ± 0.009 | 0.031 ± 0.005 |
| E5-base | rsLoRA | 0.59 | 1.3 | 0.666 | 0.02 | 0.757 ± 0.002 | 0.845 ± 0.001 | 0.161 ± 0.002 | 0.035 ± 0.007 | 0.035 ± 0.006 |
| BGE-M3 | rsLoRA | 1.57 | 3.4 | 0.666 | 0.02 | 0.760 ± 0.001 | 0.851 ± 0.001 | 0.160 ± 0.002 | 0.047 ± 0.013 | 0.041 ± 0.006 |

## Limitações a declarar

- O estudo trata só a tarefa binária (tóxico / não tóxico) do ToLD-Br, não as categorias de toxicidade.
- Cada embedder foi treinado com uma única semente. Os intervalos cobrem a amostra de teste, não a variação de retreinar o estágio 2.
- As médias valem para os modelos avaliados e para o ToLD-Br; não garantem o mesmo em outros modelos ou domínios.
- Os cenários dividem o mesmo teste. Muitos cenários foram comparados nele, embora as escolhas venham da validação.
- Os soft labels vêm do mesmo embedding que entra no classificador, e o embedder já viu os rótulos de treino. Eles não trazem informação independente nem medem discordância entre anotadores.
- O learning rate do estágio 2 difere entre full e PEFT, por escolha de protocolo. Nenhum dos dois foi otimizado por modelo.
- As reescritas geradas aprovadas na curadoria são poucas; o estudo não mede bem robustez a elas.

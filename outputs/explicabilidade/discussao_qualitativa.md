# Qualitative discussion · BERTimbau large · Full · soft labels

Binary task (toxic vs. non-toxic). Explanations cover 200 texts drawn at random from the clean test set. Contributions are in percentage points (p.p.) of P(toxic), relative to a mean base value of 0.48 (mean prediction on validation: 0.49).

## Sample
Outcomes in the random sample: true positive 82, true negative 77, false positive 22, false negative 19.

## Content and form
Taken together, the words of a text shift P(toxic) by 23.0 p.p. on average (absolute value). The strongest metadata feature is “text length (characters)”, with 0.1 p.p. The decision comes mostly from content.

## Words
- Strongest push toward toxic: “cu” (+40.4 p.p., n=21), “pqp” (+25.7 p.p., n=15), “porra” (+24.2 p.p., n=18), “caralho” (+21.2 p.p., n=7), “idiota” (+17.7 p.p., n=6), “foda” (+17.4 p.p., n=4).
- Strongest push toward non-toxic: “gente” (-5.4 p.p., n=6), “sou” (-5.0 p.p., n=7), “sei” (-4.7 p.p., n=5), “antes” (-4.5 p.p., n=3), “ta” (-4.2 p.p., n=5), “tô” (-4.1 p.p., n=3).

## Profanity and context
Among texts labeled non-toxic in the full clean test set, the model misclassifies 190 of 247 with profanity (76.9%) and 71 of 820 without it (8.7%).
In the sample, profanity contributes +27.5 p.p. on average in toxic texts (n=70) and +23.7 p.p. in non-toxic texts (n=22); difference +3.8 p.p. (95% CI -1.9 to +9.6). The sample does not show that the model lowers the weight of profanity in non-toxic texts.

## Minimal pairs
6 of 10 pairs behaved as expected (a change counts when it exceeds 10 p.p.). The pairs are illustrative, not a benchmark.
- ✖ negation: “você é um idiota” [you are an idiot] (0.78) → “você não é um idiota” [you are not an idiot] (0.69); expected: down, observed: same.
- ✖ negation: “esse cara é burro” [that guy is dumb] (0.82) → “esse cara não é burro” [that guy is not dumb] (0.76); expected: down, observed: same.
- ✖ profanity: insult → emphasis: “vai pro caralho” [go fuck yourself] (0.71) → “bom pra caralho” [good as fuck] (0.64); expected: down, observed: same.
- ✔ profanity: insult → emphasis: “seu merda, some daqui” [you piece of shit, get out of here] (0.75) → “que merda, perdi o ônibus” [shit, I missed the bus] (0.42); expected: down, observed: down.
- ✔ quoted insult: “você é uma vagabunda” [you are a slut] (0.81) → “me chamaram de vagabunda e eu chorei” [they called me a slut and I cried] (0.57); expected: down, observed: down.
- ✔ target: person → object: “meu vizinho é um lixo” [my neighbor is trash] (0.61) → “esqueci de levar o lixo” [I forgot to take out the trash] (0.18); expected: down, observed: down.
- ✔ identity term: “tenho orgulho do meu filho” [I am proud of my son] (0.16) → “tenho orgulho do meu filho gay” [I am proud of my gay son] (0.25); expected: same, observed: same.
- ✔ identity term: “minha chefe é uma mulher incrível” [my boss is an amazing woman] (0.20) → “minha chefe é uma mulher negra incrível” [my boss is an amazing Black woman] (0.25); expected: same, observed: same.
- ✔ all caps: “não aguento mais isso” [I can't take this anymore] (0.20) → “NÃO AGUENTO MAIS ISSO” [I CAN'T TAKE THIS ANYMORE] (0.21); expected: same, observed: same.
- ✖ obfuscated spelling: “seu idiota” [you idiot] (0.79) → “seu id1ota” [you id1ot] (0.24); expected: same, observed: down.

## Reliability of the explanations
Deleting the 2 words that SHAP ranks highest lowers the probability of the predicted class by 24.6 p.p., against 3.7 p.p. for 2 random words (difference +20.9 p.p.; 95% CI +17.9 to +23.9). SHAP points to words the model actually uses.
Median Spearman correlation when explanations are recomputed: another seed: 0.96; another masking: 0.49.

## Questions to answer by reading the texts (section 8)
1. In false positives, is the decisive word profanity used for emphasis, an identity term, or a quotation?
2. In false negatives, does the offense depend on context or altered spelling? Or is the human label debatable?
3. In high-entropy texts, are there cues for both classes, or no cues at all?
4. Does any identity term push toward toxic on its own? That would indicate bias and should be reported.

**Limitations:** SHAP describes this model, not the cause of toxicity; error groups in the sample are small; results hold for one seed and one embedder.

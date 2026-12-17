# Does distance-biased attention improve reading-time prediction?

**Research report · Project B · 17 December 2026**

## Abstract

On Natural Stories, a frozen GPT-2 Small model with a distance penalty in attention predicted mean log reading time better than a four-word window when the regression included only current-word features. The relative reduction in held-out mean squared error was 1.46%. Independent deletion of older words increased error by 0.40%. On matched observations, adding shared preceding-word controls reduced the apparent attention advantage from 1.50% to 0.02%. An independent short-sentence corpus provided no clear advantage for attention over a four-word window. The central finding is the sensitivity of the comparison to how preceding-word information enters the regression.

![Natural Stories estimates and matched sensitivity analysis](phase3.png)

## Question and rationale

[Futrell, Gibson and Levy (2020)](https://doi.org/10.1111/cogs.12814) link processing cost to expected surprisal across memory representations. [Hahn et al. (2022)](https://doi.org/10.1073/pnas.2217108119) study the allocation of memory resources. [De Varda and Marelli (2024)](https://aclanthology.org/2024.cmcl-1.3/) explore local attention biases. Here we compare a simple deletion channel with an intact sequence whose attention logits favor nearby words. A gap between these models could reflect differences in grammatical continuity, positional information, or stochastic measurement error. The comparison cannot isolate any one of these mechanisms.

## Materials

The corrected [Natural Stories release](https://github.com/languageMIT/naturalstories/tree/4700daad696e942f5aba23c957a7423d0de66612) (Futrell et al., 2021) provided 848,875 filtered reading times from 180 readers at 10,256 positions. We used displayed words, kept punctuation and capped context at 32 preceding words within the same story. Requiring more than eight preceding words removed 90 positions. We excluded nine remaining positions without a frequency entry and one spelling mismatch. Recorded zero counts remained eligible. The common sample comprised 10,156 words in ten stories. The [earlier four-word analysis](Natural-Stories-B.md) used 10,195 words.

For the short-sentence comparison we reused the [UCL-derived item table](https://github.com/Andrea-de-Varda/prediction-resource) from [de Varda et al.](https://doi.org/10.3758/s13428-023-02261-8), based on [Frank et al. (2013)](https://doi.org/10.3758/s13428-012-0313-y) and [Frank et al. (2015)](https://doi.org/10.1016/j.bandl.2014.10.006). The [pilot](Results-B.md) included 691 words in 172 sentences with more than four preceding words. Its outcomes were log reading time and mean N400 amplitude. No new EEG recordings were collected.

## Models

All models used the same frozen [GPT-2 Small](https://huggingface.co/openai-community/gpt2) weights. Target costs sum the negative base-two log probabilities of all target subwords, including the leading space in tokenization.

1. **Window.** Keep the most recent k displayed words, with k in {2, 4, 8}.
2. **Deletion.** For n preceding words, solve ∑ exp(−λd) = k over distances d = 1,…,n. Keep each word independently with that probability and join surviving words in order. Average costs over 50 masks per item, split equally between seeds 42 and 123. Empty histories use the document boundary token. UCL uses exhaustive enumeration at k = 4. This approximates prediction from a trace without reconstructing missing text.
3. **Attention.** Preserve the sequence. For every layer and head subtract λ times the displayed-word distance between query and key from each permitted attention logit. Future keys remain masked. Subwords of one word have zero mutual distance. The query immediately before a target is usually on the preceding word. The same λ calibrates the slope, while actual attention depends on learned scores and normalization. With n = 32, slopes are 0.4055, 0.2230 and 0.1150. These settings do not equate the amount of accessible information.
4. **Zero bias.** Retain all available words up to the context cap with λ = 0.

The attention runs used float32. Natural Stories deletion and window runs used float16 inference with float32 loss. Zero bias reproduced standard hidden states exactly on a test batch. Changing later tokens left the first four hidden positions unchanged. Across items, the zero-bias score differed from earlier full-context scores by 0.031 bits RMS on Natural Stories and 0.008 on UCL. Recomputed four-word scores differed by 0.019 bits RMS on Natural Stories. Small numerical differences and deletion sampling noise remain potential confounds.

## Evaluation

We fit ordinary least squares with training-fold standardization. Natural Stories predictors were displayed length, log(1 + Google Books unigram count), position, a punctuation indicator and one surprisal score. Each word contributed equally to predicting mean log RT. We held out each story in turn. UCL used five sentence-grouped folds with length, frequency and position controls. Pooled gain is 100 × (1 − model SSE / reference SSE). Intervals resample paired story or sentence totals 10,000 times with predictions held fixed. They omit retraining and Monte Carlo uncertainty. Comparisons are exploratory, with no multiplicity adjustment. Readers can recur across stories.

## Findings

| Setting | Deletion vs window | Attention vs window | Attention vs deletion |
|---|---:|---:|---:|
| 2 | −0.10% [−0.22, −0.01] | +1.76% [0.63, 2.77] | +1.86% [0.83, 2.82] |
| 4 | −0.40% [−0.56, −0.22] | +1.46% [0.91, 1.95] | +1.86% [1.19, 2.45] |
| 8 | −0.29% [−0.61, 0.00] | +0.02% [−0.38, 0.40] | +0.30% [0.09, 0.58] |

Against zero bias the four-word attention setting gained 1.04% [0.04, 1.83] with current-word features. Comparing gains across rows cannot identify an optimal budget because each window changes too.

### How much depends on the preceding word?

Restricting all three regressions to the same 10,136 words yielded the following four-word attention gains over the corresponding window.

| Regression | Gain [95% interval] | Stories favoring attention |
|---|---:|---:|
| Current word only | +1.495% [0.899, 2.011] | 9/10 |
| Add preceding lexical features and each model’s own preceding surprisal | +0.353% [−0.844, 1.859] | 5/10 |
| Add preceding lexical features and the same zero-bias preceding surprisal | +0.020% [−0.406, 0.617] | 4/10 |

The shared-lag analysis and matched rerun were added after inspecting the model-specific lag results. Against zero bias, four-word attention lost 1.49% with model-specific lags and 0.22% with a shared lag. Overlap with preceding-word predictors is a plausible explanation. This analysis cannot establish causal spillover or distinguish the contributions of lexical features and surprisal.

### Short sentences and N400

On UCL, four-word attention relative to the window changed reading-time error by a gain of −1.06% [−2.24, 0.24] and N400 error by +1.62% [−0.42, 3.68]. Both intervals include zero. For N400, attention underperformed zero bias by 1.84% [0.05, 3.73] in relative error. Differences in corpus, sample and controls prevent a direct inference about context length or neural mechanisms.

## Interpretation and reproducibility

The clearest improvement appears in a regression that omits prior-word features. Whether attention adds independent information should be tested on unseen material with predeclared lag controls. Only ten stories informed the main comparison. No result here estimates a human memory span.

[All contrasts](phase3.csv) · [Story contributions](phase3_stories.csv)

Use the [original environment](../README.md), existing pilot scores and [Natural Stories inputs and scores](Natural-Stories-B.md). From the project root run the following in order. Use a fresh output folder for changed budget configurations because completed budget files are cached.

~~~sh
python B/budget_b.py
python B/attention_b.py
python B/compare_b.py
python B/plot_phase3.py
~~~

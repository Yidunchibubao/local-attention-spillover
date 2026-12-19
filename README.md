# Local Attention and Spillover in Reading-Time Prediction

Does giving nearby words more weight help GPT-2 predict how long people spend reading a word? This project compares fixed windows, stochastic forgetting and a distance penalty in self-attention.

**The apparent advantage of local attention shrank after accounting for the preceding word.** In two English self-paced reading corpora, the adjusted estimates were close to zero. The results do not establish equivalence or identify a human memory span.

[Two-page research report](reports/Reading-time-and-spillover.pdf) · [Interview slides](reports/Reading-time-interview.pptx) · [Model definitions and earlier experiments](B/Report-B-EN.md) · [中文实验记录](B/Natural-Stories-B.md)

## Results

Percentage reduction in held-out mean squared error for local attention relative to a four-word window. Positive values favor local attention. The same words enter every comparison within a corpus.

| Prior words controlled | [Natural Stories](B/NS_spill.csv) · 10,096 positions | [Brown](B/Brown_spill.csv) · 7,032 positions |
|---|---:|---:|
| None | +1.553% | +0.557% |
| One | +0.025% | −0.089% |
| Two | −0.235% | −0.166% |
| Three | −0.259% | −0.188% |

Each lag includes length, frequency, punctuation and shared surprisal from unmodified GPT-2. With one lag the paired bootstrap intervals were −0.417% to +0.645% and −0.595% to +0.348%, respectively. We held out entire passages and resampled their errors with predictions fixed. Only 10 and 13 passages were available. The analysis is exploratory.

Participant-level analyses used crossed reader and item intercepts. See [Natural Stories](B/NS_mixed.csv) and [Brown](B/Brown_mixed.csv) for in-sample model comparisons. These answer a different question from prediction on held-out passages.

### Earlier experiment

![Window, deletion and attention models before the three-lag sample restriction](B/phase3.png)

The earlier experiment used a larger sample because it required fewer valid prior positions. Its 2, 4 and 8 settings calibrate attention slopes and do not specify a literal attention capacity.

## Reproduction

Run commands from the repository root in a fresh Python 3.10 environment. Full scoring requires an NVIDIA GPU and a compatible CUDA build of PyTorch (tested with 2.7.1+cu118). Keep Python assertions enabled. Numerical results can differ slightly by hardware. Use a fresh checkout when changing settings because some scripts reuse cached scores.

1. Install the CUDA build of PyTorch, then run `python -m pip install -r requirements.txt`. To check the published summaries without datasets or a GPU, run `python verify.py` using the Python standard library.
2. Download config.json, tokenizer.json and model.safetensors from [GPT-2 Small](https://huggingface.co/openai-community/gpt2/tree/main) into `gpt2/`. Save [all_measures.csv](https://raw.githubusercontent.com/Andrea-de-Varda/prediction-resource/main/all_measures.csv) at the repository root. The analysis checks the input table and weights against recorded SHA-256 hashes.
3. Run the following sequence. The Natural Stories and Brown fetchers download the public data and verify checksums. Intermediate files remain local. The report script renders the prepared summary using the published tables and fixed narrative, so update the narrative if changing the analysis.

```sh
python prepare_a.py
python score_a.py
python B/simulate_b.py
python B/score_b.py
python B/analyze_b.py
python B/refit_b.py
python B/audit_ns.py
python B/calibrate_ns.py
python B/score_ns.py
python B/analyze_ns.py
python B/check_ns.py
python B/figure_ns.py
python B/budget_b.py
python B/attention_b.py
python B/compare_b.py
python B/plot_phase3.py
python B/spill.py
python B/mixed_b.py
python B/fetch_brown.py
python B/brown_b.py
python B/report_spill.py
```

The Brown analysis combines the released splits, verifies the trial alignment and constructs new document folds. Its frequency proxy differs from Natural Stories. The final mixed models include 835,338 and 133,005 observations, respectively. The PDF rebuild goes to `B/output/pdf/`.

## Data and acknowledgments

- [Natural Stories, Futrell et al. (2021)](https://github.com/languageMIT/naturalstories/tree/4700daad696e942f5aba23c957a7423d0de66612). Corrected release, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This project computes derived word scores and aggregate comparisons.
- [Brown SPR, Shain et al. release](https://osf.io/6wvqe/), folder SPR_brown.
- [de Varda et al.](https://doi.org/10.3758/s13428-023-02261-8), [Frank et al. (2013)](https://doi.org/10.3758/s13428-012-0313-y) and [Frank et al. (2015)](https://doi.org/10.1016/j.bandl.2014.10.006) for the UCL pilot.
- [Futrell et al. (2020)](https://doi.org/10.1111/cogs.12814) and [De Varda & Marelli (2024)](https://aclanthology.org/2024.cmcl-1.3/) for theoretical and methodological background.

Original datasets, participant identifiers, trial-level outputs and model weights are excluded. Consult the original sources for terms of access and reuse.

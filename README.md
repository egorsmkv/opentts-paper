# OpenTTS-UK: A Cleaned and Annotated Multi-Speaker Ukrainian Text-to-Speech Corpus

[![Website](https://img.shields.io/badge/website-egorsmkv.github.io%2Fopentts--paper-1b64be)](https://egorsmkv.github.io/opentts-paper/)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](https://egorsmkv.github.io/opentts-paper/opentts-uk.pdf)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-Yehor%2Fopentts--uk-ffcc4d)](https://huggingface.co/datasets/Yehor/opentts-uk)

**Yehor Smoliakov** ([ORCID](https://orcid.org/0000-0002-8272-2095)) ·
[Institute of Information Technologies and Systems of the National Academy of Sciences of Ukraine](https://iits.org.ua/)

This repository hosts the website of the paper, with audio samples, benchmark results and figures, in
[English](https://egorsmkv.github.io/opentts-paper/), [Ukrainian](https://egorsmkv.github.io/opentts-paper/uk/),
[German](https://egorsmkv.github.io/opentts-paper/de/), [French](https://egorsmkv.github.io/opentts-paper/fr/),
[Spanish](https://egorsmkv.github.io/opentts-paper/es/),
[Portuguese](https://egorsmkv.github.io/opentts-paper/pt/), [Italian](https://egorsmkv.github.io/opentts-paper/it/), [Polish](https://egorsmkv.github.io/opentts-paper/pl/), [Greek](https://egorsmkv.github.io/opentts-paper/el/), [Turkish](https://egorsmkv.github.io/opentts-paper/tr/), [Arabic](https://egorsmkv.github.io/opentts-paper/ar/) and [Hebrew](https://egorsmkv.github.io/opentts-paper/he/) (right-to-left), [Chinese](https://egorsmkv.github.io/opentts-paper/zh/),
[Hindi](https://egorsmkv.github.io/opentts-paper/hi/), [Japanese](https://egorsmkv.github.io/opentts-paper/ja/) and [Korean](https://egorsmkv.github.io/opentts-paper/ko/).

## About

OpenTTS-UK is a multi-speaker Ukrainian TTS corpus built from five openly released voices that read Ukrainian
fiction, cleaned and annotated for training and evaluating speech synthesis.

| | |
|---|---|
| Speech | 24.45 h at 48 kHz, 23,738 utterances |
| Speakers | 5: kateryna, lada, tetiana (female); mykyta, oleksa (male) |
| Splits | train / validation / test, sentence-disjoint across speakers (1,198 test utterances) |
| Per utterance | normalised text, text with lexical stress, written form with digits, original text, ASR transcript, CER |
| Licence | Apache 2.0 (lada, mykyta, oleksa, tetiana), CC BY-NC (kateryna) |

The cleaning pipeline normalises the text while keeping stress marks aligned, trims silence, normalises loudness,
removes text–audio mismatches with an ASR model and checks the stress marks with a stress tagger.

## Benchmark

Open voice-cloning models and speaker-dependent models are evaluated on the test split with UTMOS, CER
(w2v-bert-v6) and speaker similarity. Listen to the samples and see the full table on the
[website](https://egorsmkv.github.io/opentts-paper/#samples).

## Quick start

```python
from datasets import load_dataset

ds = load_dataset("Yehor/opentts-uk", "lada", split="train")
row = ds[0]
print(row["text"], row["text_stressed"])
```

## Repository layout

| Path | Contents |
|---|---|
| `index.html`, `<lang>/index.html` | English; Ukrainian, German, French, Spanish, Portuguese, Italian, Polish, Greek, Turkish, Arabic and Hebrew (RTL), Chinese, Hindi, Japanese and Korean |
| `opentts-uk.pdf`, `opentts-uk.<lang>.pdf` | the paper and its translations (uk, de, fr, es, pt, it, pl, el, tr, ar, he, zh, hi, ja, ko) |
| `samples/<system>/<id>.mp3` | audio samples: recordings (`gt`) and synthesis of each system |
| `figures/`, `figures/<lang>/` | corpus statistics, with labels in each language |
| `paper/` | LaTeX source of the paper: `main.tex`, `references.bib`, the generated results table and the figures |
| `paper/i18n/<lang>/` | LaTeX sources of the translations, with translated tables and figures |
| `scripts/dataset/` | corpus processing: text normalisation, audio trimming, ASR filtering, stress fixes, figures |
| `scripts/eval/` | benchmark: synthesis with each system, ASR, UTMOS/CER/SIM and aggregation |
| `scripts/site/` | the generator of this website |

## Building the paper

```bash
cd paper
xelatex main && bibtex main && xelatex main && xelatex main
```

The translations build the same way inside `paper/i18n/<lang>/` (XeLaTeX, polyglossia). They need the Noto fonts
(Liberation Serif/Sans with Greek, Noto Naskh Arabic, Noto Serif/Sans Hebrew, Noto Serif/Sans CJK SC/JP/KR, Noto Serif/Sans Devanagari), the `xecjk` and `bidi` packages, and
hyphenation patterns for French, German, Spanish, Portuguese, Italian, Greek, Turkish, Polish, Ukrainian and Hindi (Italian also needs `hyph-quote-it.tex`). `ctexhook.sty` in the Chinese, Japanese and Korean folders
is a minimal stand-in for the file of the same name from ctex, which xeCJK loads. `paper/i18n/translate_table.py`
turns the English results table into a translated one with `i18n/<lang>/tab_labels.json`. The results table comes from
`paper/make_tab_tts.py` (`scripts/eval/aggregate.py` writes the `results.json` it reads); the figures come from
`scripts/dataset/dataset_figures.py` and `phoneme_matrix.py`, with `PAPER=1` for the paper size and
`FIG_LANG=<lang>` for translated labels (`figure_labels.json`).

## Citation

```bibtex
@misc{smoliakov2026opentts,
  author    = {Yehor Smoliakov},
  title     = {{OpenTTS-UK}: A Cleaned and Annotated Multi-Speaker {U}krainian Text-to-Speech Corpus},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/Yehor/opentts-uk}
}
```

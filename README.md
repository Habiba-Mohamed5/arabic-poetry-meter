# Which meter is this verse?

Arabic poetry is written in one of sixteen meters (بحور), and the meter is what
makes a line sound like a line. This repo reads a single verse and names its
meter among fourteen: **53.9% accuracy and 0.5305 macro-F1** on 8,316 held-out
verses, against a 9.25% majority-class baseline.

![one verse per meter](reports/meter_samples.png)

The interesting number is not 53.9%. It is 45.6%: what the same model scores
when the diacritics are removed. The meter lives in the vowels, and most modern
Arabic poetry is written without them.

## Results

| | |
| --- | --- |
| Test accuracy | **53.9%** |
| Test macro F1 | **0.5305** |
| Majority baseline | 9.25% |
| Test verses | 8,316 (never trained on) |
| Training verses | 47,124 |
| Meters | 14 |
| Features | 240,427 (character 1-5-grams + word 1-2-grams, TF-IDF) |
| Model | linear SVM, C=0.5 |
| Training time | 28 s on 1 vCPU, 2 GB RAM, no GPU |

![per meter](reports/per_meter_f1.png)

Per meter, weakest first:

| Meter | F1 | Verses in test |
| --- | --- | --- |
| المديد Madeed | 0.34 | 230 |
| السريع Saree | 0.41 | 731 |
| الرجز Rajaz | 0.42 | 756 |
| الهزج Hazaj | 0.48 | 168 |
| المنسرح Munsareh | 0.48 | 681 |
| المتقارب Mutakareb | 0.50 | 758 |
| الرمل Ramal | 0.51 | 719 |
| الخفيف Khafeef | 0.53 | 759 |
| الوافر Wafer | 0.54 | 769 |
| المجتث Mujtath | 0.56 | 303 |
| البسيط Baseet | 0.60 | 752 |
| الكامل Kamel | 0.62 | 760 |
| المتدارك Mutadarak | 0.72 | 178 |
| الطويل Taweel | 0.73 | 752 |

![confusion](reports/confusion_matrix.png)

Two things stand out, and both are visible in the confusion matrix:

* **الطويل is a magnet.** The model finds 83% of the true Taweel verses, but
  only 65% of the verses it calls Taweel are Taweel. Taweel is the most common
  meter in Arabic poetry and its foot (فَعُولُنْ مَفَاعِيلُنْ) is a long, regular
  pattern that short or irregular verses drift toward.
* **المديد is the casualty.** 24% recall: it is the second-smallest class
  (1,406 verses in the whole corpus) and it shares its opening feet with Taweel
  and Baseet. The model rarely guesses it, and when it does it is usually right
  (57% precision) — it is a confidence problem, not a knowledge problem.

## What the vowel marks are worth

![ablation](reports/ablation.png)

Same features, same split, same model — the only change is that the tashkeel is
stripped before vectorising:

| Input | Accuracy | Macro F1 |
| --- | --- | --- |
| With diacritics | **53.9%** | **0.5305** |
| Without diacritics | 45.6% | 0.4499 |
| Always guess الخفيف | 9.25% | — |

Eight points, which is the honest cost of reading poetry the way people
actually write it. The corpus is 89.6% diacritised; a corpus of modern
undiacritised verse would score closer to the second row than the first.

## Quick start

```bash
pip install -r requirements.txt
python download_data.py             # ~8 MB, one public Hugging Face dataset
python train.py --stage prepare     # build both text variants, split, vectorise
python train.py --stage fit         # five candidates on the dev slice
python train.py --stage fit_final   # the shipped model, scored once on test
python train.py --stage fit_plain   # the ablation
python train.py --stage proba       # the probability model the demo uses
python train.py --stage figures
python predict.py --text "ولقد يموت المرء قبل مماته"
```

```
$ python predict.py --text "ولقد يموت المرء قبل مماته  *  ولقد يعود المرء قبل معاده"
kamel        الكامل
```

The trained `models/*.joblib` files are not committed (they are regenerable in
under a minute); run the training stages first, then `predict.py` works.

`python train.py` runs every stage in order on a machine with more than 2 GB of
RAM; the stages exist because this was built on 1 vCPU where holding the whole
run in memory was not an option.

## How it works

1. **Two variants of the same text** (`normalize.py`): `clean` keeps the
   diacritics, `undiacritized` removes them. Letters are left exactly as
   written — no alef/yaa unification — because this is edited text, not social
   media, and the spelling is part of the signal.
2. **The two hemistichs are joined** with a separator. They share one meter, and
   the separator keeps that boundary visible to the character n-grams.
3. **Character 1-5-grams plus word 1-2-grams**, TF-IDF, sublinear term
   frequency. Character n-grams do the work: a meter is a pattern of consonants
   and short vowels (مُتَفَاعِلُنْ), not a set of words, and two poems in the same
   meter can share almost no vocabulary.
4. **Linear SVM.** Candidates compared on the dev slice:

| Candidate | Features | Dev accuracy | Dev macro F1 |
| --- | --- | --- | --- |
| Naive Bayes | word | 0.263 | 0.183 |
| Logistic regression | word | 0.363 | 0.328 |
| Logistic regression | char | 0.528 | 0.518 |
| **Linear SVM** | **char + word** | **0.547** | **0.545** |

Word features alone are close to useless here — 0.363 accuracy is barely above
guessing for the common meters — which is the clearest evidence that the model
is reading rhythm and not topic.

## The browser demo

`demo/index.html` runs the model in the page with no server: open the file, paste
a verse, get fourteen probabilities and the meter the model picks.

An SVM has no probabilities, so the demo runs `models/meter_model_proba.joblib`,
an SGD logistic regression on the same features (**52.9% accuracy** against
53.9% for the SVM). `export_demo.py` then writes `demo/model.js`: the weights,
the IDF values and the n-gram index of the strongest 30,579 features, with the
coefficients stored as integers so the file stays under 4 MB.

`demo/app.js` is a second implementation of the same vectorisers and the same
one-vs-rest sigmoid. Two implementations drift, so `demo/parity.mjs` pushes 200
held-out verses through both and compares:

```
$ node demo/parity.mjs
verses checked: 200
top meter agrees with scikit-learn: 200/200 (100.0%)
largest probability gap: 4.34e-5
```

The page scores **52.6%** on the test split, against 52.9% for the full
probability model - the cost of keeping only the strongest features, stated here
rather than hidden.

## One verse it gets wrong

The failures worth showing are the confident ones. This verse is labelled
الوافر in the corpus and the model answered الطويل at 93%:

> أَلا يا حامِلي بادِر فَإِنّي · غَريبٌ بَينَهُم في مُستَقَرّي

`reports/metrics.json` keeps it under `confident_miss`, and `train.py --stage
reports` recomputes it from the test split, so the claim on the project page is
the same number as the one in the file.

## Tests

```bash
pytest -q          # 26 tests, about 5 s
```

`tests/test_normalize.py` covers the cleaning rules, `tests/test_features.py`
the vectorisers (including the fact that diacritics change the feature count),
`tests/test_model.py` the shipped model and the ablation, and
`tests/test_demo_parity.py` runs the browser port against scikit-learn.

## Limits, stated plainly

* **Fourteen meters, not sixteen.** المضارع and المقتضب are not in the corpus,
  so the model cannot answer them: it will force such a verse into one of the
  fourteen it knows.
* **Classical, edited poetry.** The verses come from a curated corpus with
  consistent orthography. A line of free verse, a song lyric, or a poem typed
  on a phone will be harder than this test set.
* **89.6% diacritised.** Real-world input usually is not; the ablation is the
  number to expect there.
* **A verse, not a poem.** The model sees one line. A poem's meter is constant,
  so classifying several lines and voting would be more reliable than any
  single line.
* **Small classes stay small.** Madeed and Hazaj have under 1,500 verses each;
  no model choice fixes that.

## Data

| Dataset | Rows | License | Use |
| --- | --- | --- | --- |
| [PoetryMTEB/ArabicPoetryMeterClassification](https://huggingface.co/datasets/PoetryMTEB/ArabicPoetryMeterClassification) | 55,440 | CC-BY-4.0 | training and test |

`download_data.py` records the URLs, sizes and sha256 of the files it fetches in
`data/manifest.json`.

## Files

```
normalize.py     the two text variants (with and without diacritics)
features.py      the TF-IDF vectorisers
train.py         stages: prepare, fit, fit_final, fit_plain, proba, figures, reports
report.py        every figure, drawn from reports/metrics.json
predict.py       one verse in, a meter out
export_demo.py   writes demo/model.js from the probability model
behance.py       the seven project pages, drawn from reports/metrics.json
demo/            the browser page: index.html, app.js, model.js, parity.mjs
tests/           pytest, including the demo parity check
reports/         metrics.json and the figures in this README
```

## License

MIT for the code — see `LICENSE`. The dataset keeps its CC-BY-4.0 license.

# Predicting online news popularity

**Waiz Afzal and Mohid Abbas** · Probability and Statistics

How well do article features predict sharing on later stories? We held out **7,951 newer articles** and trained on 31,693 older ones. Boosted trees reduced median absolute error from **638 to 533 shares**, about 16%. Mean absolute error fell only 4%, a sign that unusually large misses still matter.

![Median prediction error and ROC AUC by model on the chronological holdout](results/holdout.png)

[Evaluation code](evaluate.py) · [Metrics and feature list](results/metrics.json) · [Original exploratory notebook](news_popularity.ipynb)

## Two prediction tasks

| Model family | Mean absolute error | Median absolute error | ROC AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Constant baseline | 2,142 | 638 | 0.500 | 0.436 |
| Ridge and logistic regression | 2,123 | 710 | 0.682 | 0.620 |
| Histogram gradient boosting | **2,059** | **533** | **0.697** | **0.642** |

The regression models predict `log1p(shares)` and return to share counts for scoring. The classification target is whether an article reached **1,500 shares**, the training median. Among later articles, 43.6% reached that mark. The constant baseline predicts the training median for regression and the training positive rate for classification.

## Why split by time?

A random split mixes newer and older stories. Here, `timedelta` groups articles by days since publication at collection. Articles with 132 days or fewer form the holdout. The evaluation checks that dates and article URLs do not overlap between periods. Model fitting, scaling and threshold selection use only older rows.

The predictors exclude URLs, elapsed time, keyword popularity summaries, self-reference share counts and precomputed topic mixtures. The [notebook](news_popularity.ipynb) preserves the original exploratory statistics and random-split models. All numbers above come from the separate chronological evaluation.

**Limitations.** Newer articles had less time to accumulate shares. The data offers one observed total per story, so this split cannot measure popularity at a fixed time after publication. Results describe a historical Mashable sample. They do not establish a causal effect of changing headlines or content.

## Reproduce

1. Download [Online News Popularity from UCI](https://archive.ics.uci.edu/dataset/332/online+news+popularity) and extract `OnlineNewsPopularity.csv` into `data/`. Keep the original header.
2. Use a fresh Python 3.11 environment and run the commands below from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python evaluate.py
```

For a CSV stored elsewhere, use `python evaluate.py --csv path/to/OnlineNewsPopularity.csv`. The script writes the metrics and chart into `results/`. The raw dataset stays outside Git. To explore the original coursework, run `python -m jupyterlab news_popularity.ipynb`.

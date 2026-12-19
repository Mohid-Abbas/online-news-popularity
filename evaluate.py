"""Evaluate future publication cohorts with fixed, training-only baselines."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (mean_absolute_error, median_absolute_error,
                             roc_auc_score, average_precision_score, brier_score_loss)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent


def split(df):
    # Higher timedelta means an older article. Keep ties in one period.
    cutoff = int(df.timedelta.quantile(.20))
    train = df[df.timedelta > cutoff]
    test = df[df.timedelta <= cutoff]
    if train.empty or test.empty or train.timedelta.min() <= test.timedelta.max():
        raise ValueError("The data must contain distinct publication periods")
    if set(train.url) & set(test.url):
        raise ValueError("Article URLs overlap the holdout")
    features = [c for c in df if c not in ("url", "shares", "timedelta")
                and not c.startswith(("kw_", "self_reference_", "LDA_"))]
    return train, test, features, cutoff


def evaluate(df):
    train, test, features, cutoff = split(df)
    x, z = train[features], test[features]
    y, truth = train.shares, test.shares
    threshold = float(y.median())
    labels, actual = y >= threshold, truth >= threshold
    options = dict(max_iter=100, max_leaf_nodes=15, learning_rate=.07,
                   random_state=42, early_stopping=False)
    models = [
        ("Baseline", DummyRegressor(strategy="median"), DummyClassifier(strategy="prior")),
        ("Linear", make_pipeline(StandardScaler(), Ridge(alpha=10)),
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("Boosted trees", HistGradientBoostingRegressor(loss="absolute_error", **options),
         HistGradientBoostingClassifier(**options)),
    ]
    metrics = []
    for name, reg, clf in models:
        estimate = np.maximum(0, np.expm1(reg.fit(x, np.log1p(y)).predict(z)))
        prob = clf.fit(x, labels).predict_proba(z)[:, 1]
        metrics.append(dict(model=name, mae=mean_absolute_error(truth, estimate),
                            median_error=median_absolute_error(truth, estimate),
                            roc_auc=roc_auc_score(actual, prob),
                            average_precision=average_precision_score(actual, prob),
                            brier=brier_score_loss(actual, prob)))
    return dict(train_rows=len(train), test_rows=len(test), cutoff_days=cutoff,
                train_median=threshold, test_positive_rate=float(actual.mean()),
                features=features, metrics=metrics)


def chart(report, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4))
    names = [row["model"] for row in report["metrics"]]
    for ax, metric, title in zip(axes, ["median_error", "roc_auc"],
                                 ["Median absolute error  /  lower is better",
                                  "ROC AUC  /  higher is better"]):
        values = [row[metric] for row in report["metrics"]]
        bars = ax.barh(names, values, height=.55, color=["#99aabc", "#4375b3", "#087e72"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1 if metric == "roc_auc" else max(values)*1.3)
        ax.bar_label(bars, padding=6, fmt="%.3f" if metric=="roc_auc" else "%.0f")
        ax.set_title(title, fontsize=11, pad=12, loc="left")
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, pad=10)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(f"Later articles  /  {report['test_rows']:,} held out", fontsize=16,
                 fontweight="bold", x=.02, ha="left", color="#163551")
    fig.tight_layout(pad=1.7)
    fig.savefig(path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT/"data"/"OnlineNewsPopularity.csv")
    args = parser.parse_args()
    data = pd.read_csv(args.csv, skipinitialspace=True)
    if data.isna().any().any() or (data.shares < 0).any():
        raise ValueError("Expected complete rows and nonnegative shares")
    result = evaluate(data)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    chart(result, output/"holdout.png")
    print(pd.DataFrame(result["metrics"]).to_string(index=False))

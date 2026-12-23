"""Evaluate the trained bucketed delay-severity model on the held-out
(chronologically final) test months.

Probabilities are the prior-corrected ones the app actually serves (see the
NOTE in train.py). Because ~80% of flights are on time, "on_time" is the single
most likely bucket for almost every flight, so top-bucket accuracy and a
confusion matrix say very little. What matters instead:

  * calibration: when the model says "30% chance", does that happen ~30%?
  * log-loss vs. simply predicting the base rates (does it know anything?)
  * how well P(15+ min late) = 1 - P(on_time) ranks flights (ROC-AUC), which is
    directly comparable to the earlier binary model (v1 0.684, v2-clean 0.698)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score

from common import MODELS_DIR
from train import BUCKET_LABELS, TARGET_COL, apply_category_maps, apply_prior_correction


def load_model_and_metadata():
    booster = xgb.Booster()
    booster.load_model(str(MODELS_DIR / "model.ubj"))
    with open(MODELS_DIR / "feature_metadata.json") as f:
        metadata = json.load(f)
    return booster, metadata


def worst_bin_gap(p: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    """Largest |mean predicted - actual rate| across quantile bins of p."""
    grouped = pd.DataFrame({"p": p, "y": hit, "bin": pd.qcut(p, bins, duplicates="drop")}).groupby(
        "bin", observed=True
    )
    return float((grouped["p"].mean() - grouped["y"].mean()).abs().max())


def summarize(label: str, booster, metadata, frame: pd.DataFrame, priors, y: np.ndarray) -> None:
    k = len(BUCKET_LABELS)
    X = apply_category_maps(frame, metadata["category_maps"])[metadata["feature_order"]]
    probs = apply_prior_correction(booster.predict(xgb.DMatrix(X, enable_categorical=True)), priors)
    ll = log_loss(y, probs, labels=list(range(k)))
    ll_base = log_loss(y, np.tile(np.asarray(priors), (len(y), 1)), labels=list(range(k)))
    auc = roc_auc_score((y > 0).astype(int), 1 - probs[:, 0])
    print(f"{label}: log-loss {ll:.4f} (base-rate {ll_base:.4f}, {100 * (1 - ll / ll_base):.1f}% better), ROC-AUC {auc:.4f}")


def main():
    test = pd.read_parquet(MODELS_DIR / "_test_split.parquet")
    booster, metadata = load_model_and_metadata()

    # Flights more than ~16 days out have no forecast: the app feeds the model
    # the airport's seasonal-average weather instead. Score that too, so the
    # headline numbers (which use the real weather) aren't mistaken for what a
    # far-out booking gets.
    from ablate_features import climatology_weather  # local import: pulls in train/sklearn only when needed

    test_clim = climatology_weather(test)
    y_all = test[TARGET_COL].astype(int).to_numpy()
    print("Weather realism check (same flights, same model):")
    summarize("  with the real weather (forecast <=16 days out)", booster, metadata, test, metadata["class_priors"], y_all)
    summarize("  with seasonal-average weather (further out)   ", booster, metadata, test_clim, metadata["class_priors"], y_all)
    print()

    test = apply_category_maps(test, metadata["category_maps"])
    X_test = test[metadata["feature_order"]]
    y = test[TARGET_COL].astype(int).to_numpy()
    k = len(BUCKET_LABELS)

    raw = booster.predict(xgb.DMatrix(X_test, enable_categorical=True))  # (n, 5)
    priors = metadata["class_priors"]
    probs = apply_prior_correction(raw, priors)

    base_rates = np.bincount(y, minlength=k) / len(y)
    ll = log_loss(y, probs, labels=list(range(k)))
    ll_base = log_loss(y, np.tile(np.asarray(priors), (len(y), 1)), labels=list(range(k)))
    ll_raw = log_loss(y, raw, labels=list(range(k)))
    print(f"Log-loss: {ll:.4f}   (always predict the base rates: {ll_base:.4f};  uncorrected model: {ll_raw:.4f})")
    print("  lower is better; beating the base-rate figure means the model knows something real\n")

    late_actual = (y > 0).astype(int)
    p_late = 1 - probs[:, 0]
    print(f"P(15+ min late): actual rate {late_actual.mean():.3f}, mean predicted {p_late.mean():.3f}")
    print(f"ROC-AUC for late-vs-on-time: {roc_auc_score(late_actual, p_late):.4f}")
    print("  (earlier binary models: v1 0.684, v2-clean 0.698)\n")

    print("Calibration of P(15+ min late), by decile of predicted risk:")
    deciles = pd.qcut(p_late, 10, duplicates="drop")
    table = pd.DataFrame({"pred": p_late, "actual": late_actual, "bin": deciles}).groupby("bin", observed=True).mean()
    for _, row in table.iterrows():
        print(f"  predicted {row['pred']:.3f}   actual {row['actual']:.3f}")

    print("\nPer-bucket calibration (worst quantile-bin gap; lower is better):")
    for i, name in enumerate(BUCKET_LABELS):
        print(
            f"  {name:<12} base rate {base_rates[i]:.3f}   mean predicted {probs[:, i].mean():.3f}   "
            f"worst gap {worst_bin_gap(probs[:, i], (y == i).astype(int)):.3f}"
        )


if __name__ == "__main__":
    main()

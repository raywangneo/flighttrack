"""Offline prototype of a same-day "live mode" model.

Same model as the main one PLUS the features that only exist once a flight is
hours away (live_features.py): how late the incoming aircraft is, how long its
turnaround is, how many legs deep it is, and how late flights at the origin
and destination airports have been running recently.

Trains the main-feature model and the live model on the same sample, scores
both on the same held-out months, and saves the live model under
ml/models/live/. It is NOT deployed: using it for real needs a live feed of
tail numbers and current delays (see ml/README or the project notes), and a
second 80 MB model would not fit next to the first in Render's 512 MB.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import train as T
from ablate_features import SEED, restrict_to_complete_weather, score
from common import LIVE_FEATURES, MODELS_DIR, PROCESSED_DIR

TRAIN_SAMPLE = 3_000_000
VAL_SAMPLE = 400_000
TEST_SAMPLE = 1_000_000
N_TREES = 300
LEARNING_RATE = 0.12


def main():
    cat, num = T.feature_lists(T.DEPLOYED_GROUPS)
    live_num = num + LIVE_FEATURES
    cols = sorted(set(["FlightDate", "ArrDelayMinutes"] + cat + live_num))
    df = restrict_to_complete_weather(pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=cols))
    for c in cat:
        df[c] = df[c].astype(str)
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])
    train, val, test = T.time_based_split(df)
    rng = np.random.default_rng(SEED)
    take = lambda f, n: f.sample(n=min(n, len(f)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    train, val, test = take(train, TRAIN_SAMPLE), take(val, VAL_SAMPLE), take(test, TEST_SAMPLE)

    priors = train[T.TARGET_COL].value_counts(normalize=True).reindex(range(len(T.BUCKET_LABELS))).fillna(0).to_numpy()
    maps = T.build_category_maps(pd.concat([train, val, test]), cat)

    results = {}
    for name, numeric in (("main features", num), ("main + live features", live_num)):
        model, _ = T.fit_xgboost(train, val, maps, cat, numeric, n_estimators=N_TREES, learning_rate=LEARNING_RATE)
        ll, base, auc = score(model, test, maps, cat, numeric, priors)
        results[name] = (ll, base, auc, model, numeric)
        print(f"{name:22s} best_iter={model.best_iteration:3d} log-loss={ll:.4f} (base {base:.4f}) AUC={auc:.4f}", flush=True)

    (ll0, base, auc0, _, _), (ll1, _, auc1, live_model, live_cols) = results["main features"], results["main + live features"]
    print(f"\nlive features: log-loss {ll0:.4f} -> {ll1:.4f} ({100 * (ll0 - ll1) / ll0:.1f}% better), AUC {auc0:.4f} -> {auc1:.4f}")

    # How much of the lift comes from flights where the aircraft chain is known?
    chained = test["first_flight_of_day"].to_numpy() == 0
    print(f"flights with a known inbound aircraft: {chained.mean():.1%} of the test sample")

    out = MODELS_DIR / "live"
    out.mkdir(parents=True, exist_ok=True)
    live_model.get_booster().save_model(str(out / "model_live.ubj"))
    with open(out / "feature_metadata_live.json", "w") as f:
        json.dump(
            {
                "feature_order": cat + live_num,
                "categorical_cols": cat,
                "numeric_cols": live_num,
                "live_only_cols": LIVE_FEATURES,
                "category_maps": maps,
                "class_priors": priors.tolist(),
                "bucket_labels": T.BUCKET_LABELS,
                "trained_on_rows": len(train),
                "test_log_loss": ll1,
                "test_auc": auc1,
            },
            f,
            indent=2,
        )
    print(f"saved prototype to {out}")


if __name__ == "__main__":
    sys.exit(main())

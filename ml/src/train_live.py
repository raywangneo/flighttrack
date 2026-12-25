"""Train the live-mode add-on: what the inbound airplane changes, close to departure.

The add-on is a small booster that starts from the main model's raw scores
(XGBoost base_margin) and learns only the correction the airplane's day so far
justifies. That keeps the main model untouched, keeps the add-on small enough to
sit beside it in the 512 MB serving tier, and means predictions without live
data are exactly what they were.

Every input is built "as of" a lead time before departure (lead_time_check.py),
drawn at random per flight so one model serves any time in the last few hours.
Run after train.py (the add-on is only valid for the exact main model it was
trained on), then promote_model.py:

    python train_live.py
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

import train as T
from ablate_features import SEED
from common import MODELS_DIR, PROCESSED_DIR
from lead_time_check import CHAIN_COLS, chain_features, prepare_flights

LEADS_HOURS = [0.5, 1, 2, 3, 4, 6]
FEATURES = CHAIN_COLS + ["lead_hours"]
TRAIN_SAMPLE = 3_000_000
VAL_SAMPLE = 400_000
TEST_SAMPLE = 1_000_000
MAX_TREES = 400
LEARNING_RATE = 0.1
LIVE_DIR = MODELS_DIR / "live"


def main_margins(booster, meta, frame):
    """The main model's raw per-class scores, computed the way the backend does."""
    X = frame[meta["feature_order"]].copy()
    for col, categories in meta["category_maps"].items():
        X[col] = pd.Categorical(X[col].astype(str), categories=categories)
    out = [
        booster.predict(xgb.DMatrix(X.iloc[i : i + 500_000], enable_categorical=True), output_margin=True)
        for i in range(0, len(X), 500_000)
    ]
    return np.concatenate(out).astype("float32")


def softmax(margins):
    e = np.exp(margins - margins.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def measure(raw, y, priors):
    p = T.apply_prior_correction(raw, priors)
    return (
        float(log_loss(y, p, labels=list(range(len(T.BUCKET_LABELS))))),
        float(roc_auc_score((y > 0).astype(int), 1 - p[:, 0])),
    )


def main():
    model_path = MODELS_DIR / "model.ubj"
    with open(MODELS_DIR / "feature_metadata.json") as f:
        meta = json.load(f)
    main_booster = xgb.Booster()
    main_booster.load_model(str(model_path))
    priors = meta["class_priors"]

    cols = sorted(set(["FlightDate", "ArrDelayMinutes"] + meta["feature_order"]))
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=cols)
    df["row"] = np.arange(len(df), dtype=np.int64)
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])
    train, val, test = T.time_based_split(df)
    rng = np.random.default_rng(SEED)
    take = lambda fr, n: fr.sample(n=min(n, len(fr)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    train, val, test = take(train, TRAIN_SAMPLE), take(val, VAL_SAMPLE), take(test, TEST_SAMPLE)
    del df
    parts = {"train": train, "val": val, "test": test}

    print("main model scores...", flush=True)
    margins = {name: main_margins(main_booster, meta, part) for name, part in parts.items()}

    print("airplane history as of each lead time...", flush=True)
    flights = prepare_flights()
    targets = np.concatenate([p["row"].to_numpy() for p in parts.values()])
    for part in parts.values():
        r = part["row"].to_numpy()
        assert np.allclose(flights["arr_delay_raw"][r], part["ArrDelayMinutes"].to_numpy()), "rows do not line up"
    chain = chain_features(flights, targets, LEADS_HOURS)
    del flights
    bounds = np.cumsum([0] + [len(p) for p in parts.values()])
    slices = {name: slice(bounds[i], bounds[i + 1]) for i, name in enumerate(parts)}
    # (leads, flights, features)
    cube = np.stack(
        [np.column_stack([chain[L][c] for c in CHAIN_COLS] + [np.full(len(targets), L, dtype=np.float32)])
         for L in LEADS_HOURS]
    ).astype("float32")
    del chain

    def mixed(name):
        rows = np.arange(slices[name].start, slices[name].stop)
        pick = rng.integers(len(LEADS_HOURS), size=len(rows))
        return pd.DataFrame(cube[pick, rows], columns=FEATURES)

    X_train, X_val = mixed("train"), mixed("val")
    y_train, y_val = train[T.TARGET_COL], val[T.TARGET_COL]
    model = xgb.XGBClassifier(
        objective="multi:softprob", num_class=len(T.BUCKET_LABELS), max_depth=6,
        n_estimators=MAX_TREES, learning_rate=LEARNING_RATE, eval_metric="mlogloss", early_stopping_rounds=20,
    )
    print("training the add-on...", flush=True)
    model.fit(
        X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train), base_margin=margins["train"],
        eval_set=[(X_val, y_val)], sample_weight_eval_set=[compute_sample_weight("balanced", y_val)],
        base_margin_eval_set=[margins["val"]], verbose=False,
    )
    booster = model.get_booster()[: model.best_iteration + 1]
    print(f"best iteration: {model.best_iteration}", flush=True)

    y = test[T.TARGET_COL].to_numpy()
    plain_ll, plain_auc = measure(softmax(margins["test"]), y, priors)
    print(f"main model alone     log-loss={plain_ll:.4f} AUC={plain_auc:.4f}")
    by_lead = {}
    for i, L in enumerate(LEADS_HOURS):
        X = pd.DataFrame(cube[i, slices["test"]], columns=FEATURES)
        raw = booster.predict(xgb.DMatrix(X, base_margin=margins["test"]))
        ll, auc = measure(raw, y, priors)
        by_lead[str(L)] = {"log_loss": ll, "auc": auc}
        print(f"with add-on, {L:>3}h   log-loss={ll:.4f} AUC={auc:.4f}", flush=True)

    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(LIVE_DIR / "model_live.ubj"))
    with open(LIVE_DIR / "feature_metadata_live.json", "w") as f:
        json.dump(
            {
                "feature_order": FEATURES,
                "main_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "max_lead_hours": max(LEADS_HOURS),
                "min_lead_hours": min(LEADS_HOURS),
                "test_main_only": {"log_loss": plain_ll, "auc": plain_auc},
                "test_by_lead_hours": by_lead,
            },
            f,
            indent=2,
        )
    print(f"saved to {LIVE_DIR}")


if __name__ == "__main__":
    sys.exit(main())

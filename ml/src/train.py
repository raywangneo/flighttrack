"""Train a flight-delay-severity classifier on ml/data/processed/features.parquet.

Predicts which of 5 delay-severity buckets a flight will land in, rather
than a single binary "delayed >=15min" flag:
  on_time (<15min), little_late (15-30), late (30-60), very_late (60-120),
  mega_late (>120min). Early arrivals are treated as on_time.

Feature set is the "deployable-clean" set validated earlier this session:
schedule + weather + congestion + rolling recent performance. Upstream
aircraft-delay features (prior_arr_delay, scheduled_turnaround_minutes,
first_flight_of_day) were deliberately dropped — an ablation showed they
give a large offline accuracy boost but are undeployable (a future flight's
aircraft assignment is unknowable in advance), and training on them while
always imputing constant defaults at serving time actually performed worse
than not having them at all (distribution shift from the imputed constant).

Uses a strictly time-based train/val/test split (never random) since flight
delay patterns are temporally correlated — a random row-level split would
let the model see the same storm or route pattern in both train and test,
inflating validation metrics relative to how the model is actually used.

Fits a quick LogisticRegression baseline first as a pipeline sanity check,
then an XGBoost multi-class classifier (native categorical support, so
Airline/Origin/Dest don't need one-hot encoding). Serializes:
  - ml/models/model.ubj             (XGBoost native binary format, portable —
                                     UBJSON rather than JSON because the JSON
                                     loader needs ~4x more peak RAM, which
                                     matters on the 512 MB serving tier)
  - ml/models/feature_metadata.json (feature order, category maps, class priors)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from common import CONGESTION_FEATURES, MODELS_DIR, PROCESSED_DIR, WEATHER_FEATURES

FEATURES_PATH = PROCESSED_DIR / "features.parquet"

# Feature groups. Kept separate so ablate_features.py can measure what each
# group adds, and so the deployed model's feature list is explicit.
BASE_CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]
BASE_NUMERIC = [
    "sched_dep_hour",
    "sched_arr_hour",
    "DayOfWeek",
    "Month",
    "Distance",
    "CRSElapsedTime",
    "origin_hourly_traffic",
    "dest_hourly_traffic",
    "rolling_ontime_rate",
]
_ORIGINAL_WEATHER = [
    "precipitation", "rain", "snowfall", "wind_speed_10m", "wind_gusts_10m", "cloud_cover", "cloud_cover_low",
]
_EXTRA_WEATHER = [v for v in WEATHER_FEATURES if v not in _ORIGINAL_WEATHER]


def _both_ends(names):
    return [f"{side}_{n}" for side in ("origin", "dest") for n in names]


GROUPS = {
    "weather_basic": {"categorical": [], "numeric": _both_ends(_ORIGINAL_WEATHER)},
    # temperature, dew-point spread, pressure, snow depth, wind direction,
    # thunderstorm / fog / freezing-precipitation flags
    "weather_extra": {"categorical": [], "numeric": _both_ends(_EXTRA_WEATHER)},
    "calendar": {"categorical": ["holiday_name"], "numeric": ["holiday_offset", "long_weekend"]},
    # total operations, 3-hour window and utilization at both airports
    # (origin/dest_hourly_traffic are in the base set)
    "congestion": {
        "categorical": [],
        "numeric": [c for c in CONGESTION_FEATURES if c not in ("origin_hourly_traffic", "dest_hourly_traffic")],
    },
}


def feature_lists(groups):
    """Column lists for BASE + the named groups, in a stable order."""
    cat, num = list(BASE_CATEGORICAL), list(BASE_NUMERIC)
    for g in groups:
        cat += GROUPS[g]["categorical"]
        num += GROUPS[g]["numeric"]
    return cat, num


DEPLOYED_GROUPS = ["weather_basic", "weather_extra", "calendar", "congestion"]
CATEGORICAL_COLS, NUMERIC_COLS = feature_lists(DEPLOYED_GROUPS)
TARGET_COL = "delay_bucket"

BUCKET_EDGES = [15, 30, 60, 120]  # minutes
BUCKET_LABELS = ["on_time", "little_late", "late", "very_late", "mega_late"]


def derive_bucket(arr_delay_minutes: pd.Series) -> pd.Series:
    delay = arr_delay_minutes.clip(lower=0)  # early arrivals count as on_time
    bins = [-0.01] + BUCKET_EDGES + [float("inf")]
    return pd.cut(delay, bins=bins, labels=range(len(BUCKET_LABELS))).astype(int)


def time_based_split(df: pd.DataFrame):
    df = df.sort_values("FlightDate").reset_index(drop=True)
    months = df["FlightDate"].dt.to_period("M")
    unique_months = sorted(months.unique())
    if len(unique_months) < 6:
        raise RuntimeError(
            f"Only {len(unique_months)} distinct months in the data — need enough "
            "history for a meaningful time-based split. Download more months first."
        )
    n_val = max(1, round(len(unique_months) * 0.1))
    n_test = max(1, round(len(unique_months) * 0.1))
    train_months = unique_months[: -(n_val + n_test)]
    val_months = unique_months[-(n_val + n_test) : -n_test]
    test_months = unique_months[-n_test:]

    train = df[months.isin(train_months)]
    val = df[months.isin(val_months)]
    test = df[months.isin(test_months)]
    print(
        f"split: train={train_months[0]}..{train_months[-1]} ({len(train):,} rows), "
        f"val={val_months[0]}..{val_months[-1]} ({len(val):,} rows), "
        f"test={test_months[0]}..{test_months[-1]} ({len(test):,} rows)"
    )
    return train, val, test


def fit_baseline(train: pd.DataFrame, val: pd.DataFrame) -> float:
    from sklearn.metrics import accuracy_score, log_loss

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ]
    )
    pipe = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000))])
    train_filled = train[NUMERIC_COLS].fillna(train[NUMERIC_COLS].median())
    val_filled = val[NUMERIC_COLS].fillna(train[NUMERIC_COLS].median())

    X_train = pd.concat([train[CATEGORICAL_COLS].reset_index(drop=True), train_filled.reset_index(drop=True)], axis=1)
    X_val = pd.concat([val[CATEGORICAL_COLS].reset_index(drop=True), val_filled.reset_index(drop=True)], axis=1)

    pipe.fit(X_train, train[TARGET_COL])
    acc = accuracy_score(val[TARGET_COL], pipe.predict(X_val))
    ll = log_loss(val[TARGET_COL], pipe.predict_proba(X_val), labels=list(range(len(BUCKET_LABELS))))
    print(f"baseline LogisticRegression val accuracy: {acc:.4f}, log-loss: {ll:.4f}")
    return acc


def build_category_maps(df: pd.DataFrame, categorical_cols=None) -> dict[str, list[str]]:
    return {col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in (categorical_cols or CATEGORICAL_COLS)}


def apply_category_maps(df: pd.DataFrame, category_maps: dict[str, list[str]]) -> pd.DataFrame:
    df = df.copy()
    for col, categories in category_maps.items():
        df[col] = pd.Categorical(df[col].astype(str), categories=categories)
    return df


# 500 trees x 5 classes is about as large a model as the 512 MB serving tier
# can load (see the UBJSON note above), and the previous run hit that cap
# without early-stopping (best iteration 499 of 500 at learning rate 0.05).
# A somewhat larger step lets the same-size model converge inside the cap.
LEARNING_RATE = 0.07
N_ESTIMATORS = 500


def fit_xgboost(
    train: pd.DataFrame,
    val: pd.DataFrame,
    category_maps: dict[str, list[str]],
    categorical_cols=None,
    numeric_cols=None,
    n_estimators: int = N_ESTIMATORS,
    learning_rate: float = LEARNING_RATE,
):
    train = apply_category_maps(train, category_maps)
    val = apply_category_maps(val, category_maps)

    feature_cols = list(categorical_cols or CATEGORICAL_COLS) + list(numeric_cols or NUMERIC_COLS)
    X_train, y_train = train[feature_cols], train[TARGET_COL]
    X_val, y_val = val[feature_cols], val[TARGET_COL]

    print("class balance:", y_train.value_counts().sort_index().to_dict())
    sample_weight = compute_sample_weight("balanced", y_train)
    # Early stopping picks the round that minimizes eval_set loss. If that
    # loss is unweighted while training is weighted, early stopping judges
    # against a different objective than the one being optimized — on an
    # 80%-majority-class validation set, unweighted mlogloss heavily favors
    # collapsing to the majority class, silently undoing the balanced
    # training. Weight the validation set the same way so both agree.
    sample_weight_val = compute_sample_weight("balanced", y_val)

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(BUCKET_LABELS),
        max_depth=6,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        enable_categorical=True,
        eval_metric="mlogloss",
        early_stopping_rounds=20,
    )
    model.fit(
        X_train, y_train, sample_weight=sample_weight,
        eval_set=[(X_val, y_val)], sample_weight_eval_set=[sample_weight_val],
        verbose=False,
    )
    print(f"best iteration: {model.best_iteration}")
    return model, feature_cols


# NOTE on probabilities. The model trains with "balanced" class weights so it
# learns to tell the rare, severe buckets apart instead of collapsing to
# "on time" (~80% of flights). The side effect: its raw softmax outputs behave
# as if every bucket were equally common, so they hugely overstate rare
# outcomes (measured on the test months: raw outputs implied a ~74% chance of
# a 15+ min delay for the average flight, vs a true rate of ~20%).
#
# The fix is a prior-shift correction (Elkan 2001): multiply each class's
# probability by its real-world frequency and renormalize. It undoes exactly
# the re-weighting we applied, preserves the model's ranking, and needs no
# retraining. Measured on the held-out test months it took the worst
# reliability-bin gap from 0.14-0.58 to ~0.01 per class and log-loss from 1.44
# to 0.72 (vs 0.76 for just predicting the base rates).
#
# An earlier attempt used per-class one-vs-rest isotonic calibration. That
# does NOT work here: each class is calibrated in isolation, so the 80%-class
# stays inflated while rare classes can never reach high confidence, and after
# renormalizing "on_time" swamped every prediction regardless of what the
# model ranked highest.
#
# Side effect to be aware of: with honest probabilities "on_time" is the single
# most likely bucket for nearly every flight (~99.98% of test rows), so the app
# also surfaces P(15+ min late) = 1 - P(on_time) rather than relying on the
# top bucket alone.


def apply_prior_correction(raw_probs: np.ndarray, class_priors) -> np.ndarray:
    """Undo the balanced-class-weight training: scale by real-world class
    frequencies and renormalize. Works for shape (k,) or (n, k)."""
    corrected = raw_probs * np.asarray(class_priors, dtype=float)
    return corrected / corrected.sum(axis=-1, keepdims=True)


def main():
    print(f"loading {FEATURES_PATH}...")
    df = pd.read_parquet(FEATURES_PATH)
    df["Reporting_Airline"] = df["Reporting_Airline"].astype(str)
    df["Origin"] = df["Origin"].astype(str)
    df["Dest"] = df["Dest"].astype(str)
    df[TARGET_COL] = derive_bucket(df["ArrDelayMinutes"])
    print("overall bucket distribution:", df[TARGET_COL].value_counts().sort_index().to_dict())

    train, val, test = time_based_split(df)

    fit_baseline(train, val)

    category_maps = build_category_maps(pd.concat([train, val, test]))
    model, feature_cols = fit_xgboost(train, val, category_maps)

    numeric_medians = {col: float(train[col].median()) for col in NUMERIC_COLS}

    # Real-world class frequencies, used by apply_prior_correction() (see the
    # NOTE above it). Must come from the data the model's class weights were
    # computed on: the training split.
    class_priors = (
        train[TARGET_COL].value_counts(normalize=True).reindex(range(len(BUCKET_LABELS))).fillna(0.0).tolist()
    )
    print("class priors:", dict(zip(BUCKET_LABELS, np.round(class_priors, 4))))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(MODELS_DIR / "model.ubj"))

    metadata = {
        "feature_order": feature_cols,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": NUMERIC_COLS,
        "category_maps": category_maps,
        "numeric_medians": numeric_medians,
        "target_col": TARGET_COL,
        "bucket_labels": BUCKET_LABELS,
        "bucket_edges_minutes": BUCKET_EDGES,
        "class_priors": class_priors,
    }
    with open(MODELS_DIR / "feature_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"saved model to {MODELS_DIR / 'model.ubj'}")
    print(f"saved metadata to {MODELS_DIR / 'feature_metadata.json'}")

    # Stash test set split boundaries for evaluate.py
    test.to_parquet(MODELS_DIR / "_test_split.parquet", index=False)


if __name__ == "__main__":
    main()

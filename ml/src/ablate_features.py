"""Measure what each new feature group adds, on a like-for-like basis.

Trains the same XGBoost on a random sample of the training months (the full
data would take hours per variant) with different feature sets, and scores each
on the SAME held-out test months. Only the *differences* between rows matter —
absolute numbers are a bit lower than the full model's because of the sample.

Variants:
  baseline        schedule + original 7 weather variables + typical hourly traffic
  + weather_extra temperature, dew point, pressure, snow depth, wind direction,
                  thunderstorm / fog / freezing-precip flags
  + calendar      holiday period / offset / long weekend
  + congestion    total ops, 3h window, utilization (both airports)
  all             everything above

Also scores "all" with weather replaced by seasonal climatology (what the app
really has for flights more than ~16 days out), which shows how much of the
weather gain survives in practice.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

import train as T
from common import CLIMATOLOGY_PATH, PROCESSED_DIR, WEATHER_FEATURES

SEED = 7
TRAIN_SAMPLE = 3_000_000
VAL_SAMPLE = 400_000
TEST_SAMPLE = 1_000_000
N_TREES = 250
LEARNING_RATE = 0.12

VARIANTS = [
    ("baseline", ["weather_basic"]),
    ("+ weather_extra", ["weather_basic", "weather_extra"]),
    ("+ calendar", ["weather_basic", "calendar"]),
    ("+ congestion", ["weather_basic", "congestion"]),
    ("all", T.DEPLOYED_GROUPS),
]


def restrict_to_complete_weather(df: pd.DataFrame) -> pd.DataFrame:
    """In a PREVIEW build (some airports lack the newer weather variables) only
    compare on flights where both airports have them, so every variant is scored
    on identical, fully-populated rows. A no-op for a complete build."""
    probe = ["origin_temperature_2m", "dest_temperature_2m"]
    complete = df[probe].notna().all(axis=1)
    if not complete.all():
        print(f"PREVIEW: keeping the {complete.mean():.1%} of flights whose airports have the extra weather data", flush=True)
        df = df[complete]
    return df


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = set(["FlightDate", "ArrDelayMinutes"] + T.BASE_CATEGORICAL + T.BASE_NUMERIC)
    for g in T.GROUPS.values():
        cols.update(g["categorical"] + g["numeric"])
    df = restrict_to_complete_weather(pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=sorted(cols)))
    for c in T.BASE_CATEGORICAL + ["holiday_name"]:
        df[c] = df[c].astype(str)
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])
    train, val, test = T.time_based_split(df)
    rng = np.random.default_rng(SEED)

    def take(frame, n):
        return frame.sample(n=min(n, len(frame)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)

    return take(train, TRAIN_SAMPLE), take(val, VAL_SAMPLE), take(test, TEST_SAMPLE)


def score(model, test, category_maps, cat, num, priors, frame=None):
    f = T.apply_category_maps(test if frame is None else frame, category_maps)
    raw = model.predict_proba(f[cat + num])
    p = T.apply_prior_correction(raw, priors)
    y = test[T.TARGET_COL].to_numpy()
    k = len(T.BUCKET_LABELS)
    ll = log_loss(y, p, labels=list(range(k)))
    base = log_loss(y, np.tile(priors, (len(y), 1)), labels=list(range(k)))
    auc = roc_auc_score((y > 0).astype(int), 1 - p[:, 0])
    return ll, base, auc


def climatology_weather(test: pd.DataFrame) -> pd.DataFrame:
    """Replace every weather feature by the airport's typical value for that
    month — the fallback the backend uses beyond the forecast horizon."""
    clim = pd.read_parquet(CLIMATOLOGY_PATH)
    out = test.copy()
    month = out["Month"].to_numpy()
    for side, airport_col in (("origin", "Origin"), ("dest", "Dest")):
        keys = pd.DataFrame({"iata": out[airport_col].astype(str).to_numpy(), "month": month})
        merged = keys.merge(clim, on=["iata", "month"], how="left")
        for v in WEATHER_FEATURES:
            out[f"{side}_{v}"] = merged[v].to_numpy()
    return out


def main():
    train, val, test = load()
    print(f"sample: train={len(train):,} val={len(val):,} test={len(test):,}", flush=True)
    priors = train[T.TARGET_COL].value_counts(normalize=True).reindex(range(len(T.BUCKET_LABELS))).fillna(0).to_numpy()

    rows = []
    last_model = None
    for name, groups in VARIANTS:
        cat, num = T.feature_lists(groups)
        maps = T.build_category_maps(pd.concat([train, val, test]), cat)
        model, _ = T.fit_xgboost(train, val, maps, cat, num, n_estimators=N_TREES, learning_rate=LEARNING_RATE)
        ll, base, auc = score(model, test, maps, cat, num, priors)
        rows.append((name, len(cat + num), model.best_iteration, ll, base, auc))
        print(f"{name:18s} features={len(cat + num):3d} best_iter={model.best_iteration:3d} "
              f"log-loss={ll:.4f} (base {base:.4f}) AUC={auc:.4f}", flush=True)
        last_model = (model, maps, cat, num)

    # Serving-realistic check on the full model: weather = seasonal climatology.
    model, maps, cat, num = last_model
    ll, base, auc = score(model, test, maps, cat, num, priors, frame=climatology_weather(test))
    rows.append(("all, climatology wx", len(cat + num), model.best_iteration, ll, base, auc))
    print(f"{'all, climatology wx':18s} log-loss={ll:.4f} (base {base:.4f}) AUC={auc:.4f}", flush=True)

    out = pd.DataFrame(rows, columns=["variant", "n_features", "best_iter", "log_loss", "base_rate_log_loss", "auc"])
    out["log_loss_gain_vs_baseline_%"] = 100 * (out.loc[0, "log_loss"] - out["log_loss"]) / out.loc[0, "log_loss"]
    out["auc_gain_vs_baseline"] = out["auc"] - out.loc[0, "auc"]
    print()
    print(out.round(4).to_string(index=False))
    out.to_csv(T.MODELS_DIR / "ablation_results.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())

"""How should the app handle weather for flights beyond the ~16-day forecast?

The model is trained on REAL weather, but a flight booked weeks ahead has none,
only the airport's seasonal average. Feeding that one smooth "average day" to a
model that learned from messy real days is a distribution mismatch (the full
model's AUC fell from ~0.73 to ~0.70 in ablate_features.py).

Alternative: marginalize. Score the flight under K weather conditions drawn from
real history for that airport / month / hour, and average the predicted
probabilities. That is the right expectation over the unknown weather.

Scenarios on identical test flights (never-seen months, history for the draws
taken only from the training period):
  baseline model (original 7 weather inputs):  real weather | seasonal average | K draws
  full model (new weather + calendar + ...):   real weather | seasonal average | K draws
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score

import train as T
from ablate_features import climatology_weather, restrict_to_complete_weather
from build_features import load_weather_all
from common import PROCESSED_DIR, WEATHER_FEATURES

TRAIN_SAMPLE, VAL_SAMPLE, TEST_ROWS, N_TREES, LR = 3_000_000, 400_000, 250_000, 250, 0.12
K_DRAWS = 8
SEED = 11


def fit(train, val, groups, maps_df):
    cat, num = T.feature_lists(groups)
    maps = T.build_category_maps(maps_df, cat)
    model, _ = T.fit_xgboost(train, val, maps, cat, num, n_estimators=N_TREES, learning_rate=LR)
    return model, maps, cat, num


def probs(model, maps, cat, num, frame, priors):
    f = T.apply_category_maps(frame, maps)
    raw = model.predict_proba(f[cat + num])
    return T.apply_prior_correction(raw, priors)


def weather_pool(train_end: pd.Timestamp):
    """Real hourly weather per (airport, month, hour), training period only."""
    w = load_weather_all(allow_partial=True)
    w = w[w["time"] < train_end].dropna(subset=["temperature_2m"])
    w["month"], w["hour"] = w["time"].dt.month, w["time"].dt.hour
    w = w.sort_values(["iata", "month", "hour"]).reset_index(drop=True)
    key = w["iata"] + "|" + w["month"].astype(str) + "|" + w["hour"].astype(str)
    # Rows are sorted, so each (airport, month, hour) is one contiguous run.
    starts = np.flatnonzero(key.ne(key.shift()).to_numpy())
    sizes = np.diff(np.append(starts, len(w)))
    lookup = dict(zip(key.to_numpy()[starts], range(len(starts))))
    return w, lookup, starts, sizes


def draw_weather(test: pd.DataFrame, pool, rng) -> pd.DataFrame:
    w, lookup, starts, sizes = pool
    out = test.copy()
    month = test["Month"].astype(int).astype(str)
    for side, city, hour_col in (("origin", "Origin", "sched_dep_hour"), ("dest", "Dest", "sched_arr_hour")):
        k = test[city].astype(str) + "|" + month + "|" + test[hour_col].astype(int).astype(str)
        gid = k.map(lookup)
        ok = gid.notna().to_numpy()
        g = gid.fillna(0).astype(int).to_numpy()
        pick = starts[g] + (rng.random(len(test)) * sizes[g]).astype(int)
        for v in WEATHER_FEATURES:
            vals = w[v].to_numpy()[pick].astype("float64")
            vals[~ok] = np.nan
            out[f"{side}_{v}"] = vals
    return out


def metrics(y, p):
    ll = log_loss(y, p, labels=list(range(5)))
    return ll, roc_auc_score((y > 0).astype(int), 1 - p[:, 0])


def main():
    cols = set(["FlightDate", "ArrDelayMinutes"] + T.BASE_CATEGORICAL + T.BASE_NUMERIC)
    for g in T.GROUPS.values():
        cols.update(g["categorical"] + g["numeric"])
    df = restrict_to_complete_weather(pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=sorted(cols)))
    for c in T.BASE_CATEGORICAL + ["holiday_name"]:
        df[c] = df[c].astype(str)
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])
    train, val, test = T.time_based_split(df)
    train_end = train["FlightDate"].max() + pd.Timedelta(days=1)
    train = train.sample(min(TRAIN_SAMPLE, len(train)), random_state=1).reset_index(drop=True)
    val = val.sample(min(VAL_SAMPLE, len(val)), random_state=2).reset_index(drop=True)
    test = test.sample(min(TEST_ROWS, len(test)), random_state=3).reset_index(drop=True)
    y = test[T.TARGET_COL].to_numpy()
    priors = train[T.TARGET_COL].value_counts(normalize=True).reindex(range(5)).fillna(0).to_numpy()
    all_df = pd.concat([train, val, test])

    print("building the historical weather pool...", flush=True)
    pool = weather_pool(train_end)
    rng = np.random.default_rng(SEED)
    test_clim = climatology_weather(test)
    draws = [draw_weather(test, pool, rng) for _ in range(K_DRAWS)]

    rows = []
    for label, groups in (("baseline model", ["weather_basic"]), ("full model", T.DEPLOYED_GROUPS)):
        model, maps, cat, num = fit(train, val, groups, all_df)
        real = metrics(y, probs(model, maps, cat, num, test, priors))
        point = metrics(y, probs(model, maps, cat, num, test_clim, priors))
        mc = metrics(y, np.mean([probs(model, maps, cat, num, d, priors) for d in draws], axis=0))
        rows += [(label, "real weather (forecast <=16d)", *real), (label, "seasonal-average weather", *point),
                 (label, f"{K_DRAWS} historical-weather draws averaged", *mc)]
        print(f"{label}: real {real[1]:.4f} | seasonal avg {point[1]:.4f} | draws {mc[1]:.4f}  (AUC)", flush=True)

    out = pd.DataFrame(rows, columns=["model", "weather input", "log_loss", "auc"])
    print()
    print(out.round(4).to_string(index=False))
    out.to_csv(T.MODELS_DIR / "far_out_weather_results.csv", index=False)


if __name__ == "__main__":
    main()

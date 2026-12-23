"""Does the calendar feature group help where it matters: holiday travel?

The standard test months (Aug-Oct 2026) contain almost no holidays, so
ablate_features.py cannot show what holiday features are worth. Here the
held-out window IS the holiday season: train on everything before mid-Nov 2025
(one prior Thanksgiving + Christmas to learn from), validate on the weeks just
before, test on 13 Nov 2025 - 6 Jan 2026. Compares schedule+weather with and
without the calendar group, overall and on flights inside a holiday period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import train as T
from ablate_features import restrict_to_complete_weather, score
from common import PROCESSED_DIR

TRAIN_SAMPLE, VAL_SAMPLE, N_TREES, LR = 3_000_000, 400_000, 250, 0.12
VAL_START, TEST_START, TEST_END = "2025-10-01", "2025-11-13", "2026-01-06"


def main():
    groups_a, groups_b = ["weather_basic"], ["weather_basic", "calendar"]
    cols = set(["FlightDate", "ArrDelayMinutes"] + T.BASE_CATEGORICAL + T.BASE_NUMERIC)
    for g in T.GROUPS.values():
        cols.update(g["categorical"] + g["numeric"])
    df = restrict_to_complete_weather(pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=sorted(cols)))
    for c in T.BASE_CATEGORICAL + ["holiday_name"]:
        df[c] = df[c].astype(str)
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])

    d = df["FlightDate"]
    train = df[d < VAL_START].sample(TRAIN_SAMPLE, random_state=1).reset_index(drop=True)
    val = df[(d >= VAL_START) & (d < TEST_START)].sample(VAL_SAMPLE, random_state=2).reset_index(drop=True)
    test = df[(d >= TEST_START) & (d <= TEST_END)].reset_index(drop=True)
    test = test.sample(min(1_000_000, len(test)), random_state=3).reset_index(drop=True)
    print(f"train {len(train):,} (to {VAL_START}), val {len(val):,}, test {len(test):,} ({TEST_START}..{TEST_END})", flush=True)
    in_holiday = (test["holiday_name"] != "none").to_numpy()
    print(f"test flights inside a holiday period: {in_holiday.mean():.1%}", flush=True)

    priors = train[T.TARGET_COL].value_counts(normalize=True).reindex(range(5)).fillna(0).to_numpy()
    results = {}
    for name, groups in (("no calendar", groups_a), ("with calendar", groups_b)):
        cat, num = T.feature_lists(groups)
        maps = T.build_category_maps(pd.concat([train, val, test]), cat)
        model, _ = T.fit_xgboost(train, val, maps, cat, num, n_estimators=N_TREES, learning_rate=LR)
        ll, base, auc = score(model, test, maps, cat, num, priors)
        sub = test[in_holiday].reset_index(drop=True)
        ll_h, base_h, auc_h = score(model, sub, maps, cat, num, priors)
        results[name] = (ll, auc, ll_h, auc_h, base, base_h)
        print(f"{name:14s} all test: log-loss {ll:.4f} AUC {auc:.4f} | holiday-period flights: log-loss {ll_h:.4f} (base {base_h:.4f}) AUC {auc_h:.4f}", flush=True)

    a, b = results["no calendar"], results["with calendar"]
    print(f"\ncalendar effect, all test flights:      log-loss {a[0]:.4f} -> {b[0]:.4f}, AUC {a[1]:.4f} -> {b[1]:.4f}")
    print(f"calendar effect, holiday-period flights: log-loss {a[2]:.4f} -> {b[2]:.4f}, AUC {a[3]:.4f} -> {b[3]:.4f}")


if __name__ == "__main__":
    main()

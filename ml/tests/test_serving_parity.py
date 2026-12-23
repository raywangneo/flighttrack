"""Training/serving parity checks. Run from ml/src after build_features.py,
train.py and promote_model.py:

    python ../tests/test_serving_parity.py

The backend recomputes several features from lookup tables and small functions
instead of from the BTS data the model trained on. A silent mismatch there
makes the deployed model worse than its offline numbers. This checks:

  1. weather derivation  backend `derive_features` == ml `derive_weather_features`
  2. calendar            same holiday values for every training date
  3. traffic             same congestion features for the same airport/weekday/hour
  4. arrival hour        how often the route-based estimate matches the real
                         scheduled arrival hour (a fidelity figure, not an equality)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "src"))
sys.path.insert(0, str(ROOT / "backend"))

from common import PROCESSED_DIR, WEATHER_FEATURES, WEATHER_HOURLY_VARS  # noqa: E402
from weather_features import derive_weather_features  # noqa: E402

from app import predict as P  # noqa: E402
from app.weather import derive_features  # noqa: E402

failures = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    if not ok:
        failures.append(name)


# 1. weather derivation ------------------------------------------------------
rng = np.random.default_rng(0)
n = 2000
raw = pd.DataFrame(
    {
        "precipitation": rng.gamma(0.3, 1.0, n),
        "rain": rng.gamma(0.3, 1.0, n),
        "snowfall": rng.gamma(0.1, 0.5, n),
        "wind_speed_10m": rng.uniform(0, 50, n),
        "wind_gusts_10m": rng.uniform(0, 80, n),
        "cloud_cover": rng.uniform(0, 100, n).round(),
        "cloud_cover_low": rng.uniform(0, 100, n).round(),
        "temperature_2m": rng.uniform(-25, 40, n),
        "dew_point_2m": rng.uniform(-30, 25, n),
        "pressure_msl": rng.uniform(980, 1040, n),
        "snow_depth": rng.uniform(0, 0.5, n),
        "wind_direction_10m": rng.uniform(0, 360, n).round(),
        "weather_code": rng.choice([0, 1, 3, 45, 48, 51, 56, 61, 66, 67, 71, 80, 95, 96, 99], n),
    }
)
assert list(raw.columns) == WEATHER_HOURLY_VARS
ml_side = derive_weather_features(raw)
worst = 0.0
for i in range(n):
    be = derive_features({k: float(v) for k, v in raw.iloc[i].items()})
    for f in WEATHER_FEATURES:
        worst = max(worst, abs(be[f] - float(ml_side.iloc[i][f])))
check("weather derivation matches", worst < 1e-9, f"(max abs diff {worst:.2e})")
check("feature names and order match", list(ml_side.columns) == list(P.WEATHER_FEATURES), "")
none_case = derive_features({})
check("missing inputs stay missing (not zero)", all(v is None for v in none_case.values()))
check("a real 0 stays 0 for the weather code", derive_features({"weather_code": 0})["thunder"] == 0.0)

# 2-4. calendar, traffic, arrival hour on real flights -----------------------
cols = ["FlightDate", "Origin", "Dest", "sched_dep_hour", "sched_arr_hour", "DayOfWeek", "Distance", "CRSElapsedTime",
        "holiday_name", "holiday_offset", "long_weekend",
        "origin_hourly_traffic", "dest_hourly_traffic", "origin_ops", "origin_ops_3h", "origin_util",
        "dest_ops", "dest_ops_3h", "dest_util"]
feat = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=cols)
sample = feat.sample(6000, random_state=1).reset_index(drop=True)
for c in ("Origin", "Dest", "holiday_name"):
    sample[c] = sample[c].astype(str)

cal = P._load_calendar()
bad_cal = 0
for d, name, off, lw in zip(sample["FlightDate"].dt.strftime("%Y-%m-%d"), sample["holiday_name"], sample["holiday_offset"], sample["long_weekend"]):
    b_name, b_off, b_lw = cal[d]
    same_off = (math.isnan(b_off) and pd.isna(off)) or (not math.isnan(b_off) and abs(b_off - off) < 1e-6)
    bad_cal += not (b_name == name and same_off and b_lw == lw)
check("calendar features identical for 6000 sampled flights", bad_cal == 0, f"({bad_cal} mismatches)")

bad_traffic = 0
arr_agree = 0
arr_within_1h = 0
for r in sample.itertuples(index=False):
    o = P._traffic_lookup(r.Origin, int(r.DayOfWeek), int(r.sched_dep_hour))
    (dist, elapsed, tz), known = P._estimate_route(r.Origin, r.Dest)
    dep_dt = pd.Timestamp(r.FlightDate) + pd.Timedelta(hours=int(r.sched_dep_hour))
    est_arr = dep_dt + pd.Timedelta(minutes=elapsed + tz)
    arr_agree += est_arr.hour == r.sched_arr_hour
    arr_within_1h += min((est_arr.hour - r.sched_arr_hour) % 24, (r.sched_arr_hour - est_arr.hour) % 24) <= 1
    if o is None:
        bad_traffic += 1
        continue
    ok = (
        abs(o["avg_dep_traffic"] - r.origin_hourly_traffic) < 1e-3
        and abs(o["ops"] - r.origin_ops) < 1e-3
        and abs(o["ops_3h"] - r.origin_ops_3h) < 1e-3
        and abs(o["util"] - r.origin_util) < 1e-4
    )
    bad_traffic += not ok
check("origin congestion features identical for 6000 sampled flights", bad_traffic == 0, f"({bad_traffic} mismatches)")

# (hours are stored as int8 — widen before any arithmetic, 60 * 3 would overflow)
arr_overnight = (sample["sched_arr_hour"].astype(int) < sample["sched_dep_hour"].astype(int)).to_numpy()
dest_bad = 0
for r, overnight in zip(sample.itertuples(index=False), arr_overnight):
    arr_dow_true = r.DayOfWeek % 7 + 1 if overnight else r.DayOfWeek
    d = P._traffic_lookup(r.Dest, int(arr_dow_true), int(r.sched_arr_hour))
    if d is None or abs(d["ops"] - r.dest_ops) > 1e-3 or abs(d["avg_arr_traffic"] - r.dest_hourly_traffic) > 1e-3:
        dest_bad += 1
# Overnight is inferred from whole hours here (training used minutes), so allow a small slack.
check("destination congestion features match (<1% slack for hour-boundary overnight cases)", dest_bad / len(sample) < 0.01, f"({dest_bad} of {len(sample)})")

print(f"INFO  arrival hour from the route estimate: exact {arr_agree / len(sample):.1%}, within 1h {arr_within_1h / len(sample):.1%} "
      "(departure minutes unknown in this check, so exact match is a lower bound)")

if failures:
    print(f"\n{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("\nall parity checks passed")

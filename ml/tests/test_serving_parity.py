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

# 5. live mode: the backend rebuilds the airplane's day from a flight list, the
# training code from BTS arrays. Feed both the same real history and compare.
from datetime import datetime, timezone  # noqa: E402

from app import live as L  # noqa: E402
from lead_time_check import chain_features, prepare_flights  # noqa: E402

flights = prepare_flights()
rng = np.random.default_rng(3)
targets = rng.choice(np.flatnonzero(flights["tail"] >= 0), size=2000, replace=False)
leads = [0.5, 2, 6]
expected = chain_features(flights, targets, leads)
# local minus common clock, recovered per row (every US offset is a whole hour)
offset_hours = ((flights["day"] + 3) * 1440 + flights["dep_min"] - flights["dep"]) // -60


def stamp(minutes):
    return datetime.fromtimestamp(float(minutes) * 60, tz=timezone.utc).isoformat()


def as_leg(row):
    dep, arr = flights["dep"][row], flights["arr"][row]
    return {
        "fa_flight_id": str(row),
        "scheduled_out": stamp(dep),
        "scheduled_in": stamp(arr),
        "actual_out": stamp(dep + flights["dep_delay"][row]),
        "actual_in": stamp(arr + flights["arr_delay"][row]),
        # Etc/GMT names have the sign reversed: GMT+1 means one hour behind
        "origin": {"code_iata": "X", "timezone": f"Etc/GMT{int(offset_hours[row]):+d}"},
    }


order = np.argsort(flights["tail"], kind="stable")
starts = np.searchsorted(flights["tail"][order], flights["tail"][targets], side="left")
ends = np.searchsorted(flights["tail"][order], flights["tail"][targets], side="right")
mismatch = {}
for i, row in enumerate(targets):
    same_tail = order[starts[i] : ends[i]]
    near = same_tail[np.abs(flights["dep"][same_tail] - flights["dep"][row]) <= 3 * 1440]
    legs = [as_leg(r) for r in near]
    ours = as_leg(row)
    for lead in leads:
        now = datetime.fromtimestamp(float(flights["dep"][row] - lead * 60) * 60, tz=timezone.utc)
        got, _ = L.chain_inputs(ours, legs, now)
        for col in L.CHAIN_COLS:
            a, b = got[col], float(expected[lead][col][i])
            if not ((math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-3):
                mismatch[col] = mismatch.get(col, 0) + 1
total = len(targets) * len(leads)
worst = max(mismatch.values(), default=0)
# BTS has a few impossible sequences (two departures at once) that sort either way.
check("live airplane inputs match training (<0.5% slack)", worst / total < 0.005, f"(mismatches of {total}: {mismatch or 'none'})")

live_meta = ROOT / "backend" / "app" / "model" / "feature_metadata_live.json"
if live_meta.exists():
    check("live add-on belongs to the deployed main model", P._load_live() is not None)
    check("live add-on input order", P._load_live()[1]["feature_order"] == L.CHAIN_COLS + ["lead_hours"])

# 6. posted departure delays, and what live lookup does with our own flight.
# FlightAware is replaced by canned replies, so nothing is spent.
import os  # noqa: E402
from datetime import timedelta  # noqa: E402

base = np.array([0.86, 0.06, 0.04, 0.03, 0.01])
floor_ok = True
for delay in (10, 16, 25, 40, 75, 100, 240):
    for elapsed in (60, 120, 200, 320):
        out, counted = P._apply_departure_delay(base, delay, elapsed)
        floor_ok &= counted and abs(out.sum() - 1) < 1e-9 and bool((out >= 0).all())
        floor_ok &= all(out[t:].sum() >= base[t:].sum() - 1e-9 for t in range(1, 5))
check("a posted delay never lowers the risk", floor_ok)
check("90 min late at departure reads as late", P._apply_departure_delay(base, 90, 120)[0][0] < 0.01)
check("small or unknown delays change nothing", not P._apply_departure_delay(base, 5, 120)[1]
      and not P._apply_departure_delay(base, None, 120)[1])

from app import airports as A  # noqa: E402

missing = [c for c in A.load_airports()["iata"] if A.get_timezone(c) is None]
check("every airport has a time zone", not missing, f"(missing: {missing[:5]})" if missing else "")

# live mode must keep working when the weather forecast service refuses us
import requests  # noqa: E402

from app import weather as W  # noqa: E402
from app.schemas import PredictRequest  # noqa: E402


def refused(*args, **kwargs):
    raise requests.ConnectionError()


real_get, seen = W.requests.get, []
W.requests.get = refused
W._forecast_cache.clear()
os.environ["FLIGHTAWARE_API_KEY"] = "test-not-a-real-key"
real_lookup = L.lookup
L.lookup = lambda *args: seen.append(args[-1]) or None
flight = P.load_schedule_reference().iloc[0]
today = datetime.now().strftime("%Y-%m-%d")
res = P.predict(PredictRequest(airline=flight["airline"], flight_number=flight["flight_number"], origin=flight["origin"],
                               dest=flight["dest"], scheduled_departure=f"{today}T12:00:00"))
check("live lookup still runs without a weather forecast",
      res.weather_source == "historical_average" and seen == [A.get_timezone(flight["origin"])])
W.requests.get, L.lookup = real_get, real_lookup

NOW = datetime.now(timezone.utc).replace(microsecond=0)


def fake_lookup(scheduled_in_minutes, **ours_fields):
    scheduled = NOW + timedelta(minutes=scheduled_in_minutes)
    ours = {
        "fa_flight_id": "ours", "scheduled_out": scheduled.isoformat(),
        "scheduled_in": (scheduled + timedelta(hours=2)).isoformat(), "registration": "N1",
        "origin": {"code_iata": "ATL", "timezone": "UTC"}, "destination": {"code_iata": "JFK"},
        **{k: (NOW + timedelta(minutes=v)).isoformat() if isinstance(v, int) else v for k, v in ours_fields.items()},
    }
    L._request = lambda path, params: {"total_cost": 0.0, "flights": [ours]}
    L._cache.clear()
    L._budget = L._Budget()
    return L.lookup("DL", "1", "ATL", "JFK", scheduled.replace(tzinfo=None), "UTC")


r = fake_lookup(60, estimated_out=150)
check("posted delay is picked up", r.departure_delay == 90 and r.chain is not None and not r.departed, f"({r.departure_delay})")
r = fake_lookup(60, estimated_out=150, registration=None)
check("posted delay survives a missing tail number", r.departure_delay == 90 and r.chain is None)
r = fake_lookup(-300, estimated_out=-300)
check("overdue flight counts the time already lost", r.departure_delay >= 300, f"({r.departure_delay})")
r = fake_lookup(-60, actual_out=-15)
check("departed flight uses its real departure delay", r.departed and r.departure_delay == 45, f"({r.departure_delay})")
r = fake_lookup(-200, actual_out=-190, actual_in=-20)
check("landed flight is left alone", r.departure_delay is None and r.chain is None)

if failures:
    print(f"\n{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("\nall parity checks passed")

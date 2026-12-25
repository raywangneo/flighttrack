from __future__ import annotations

import hashlib
import json
import logging
import math
from bisect import bisect_right
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from . import live
from .airports import get_lat_lon
from .schedule import load_schedule_reference
from .schemas import BucketProbabilities, LiveInfo, PredictRequest, PredictResponse
from .weather import WEATHER_FEATURES, get_weather, known_timezone

MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_VERSION = "v3-weather-calendar-congestion"

# Columns where "missing" is a real, trained-on value (XGBoost routes NaN
# natively) and must NOT be imputed with the training median. holiday_offset is
# empty on dates outside any holiday period.
NAN_IS_MEANINGFUL = {"holiday_offset"}

TRAFFIC_COLUMNS = ("avg_dep_traffic", "avg_arr_traffic", "ops", "ops_3h", "util")


@lru_cache
def _load():
    booster = xgb.Booster()
    # UBJSON, not JSON: loading the equivalent JSON file spikes to >1.3 GB of
    # RAM (it parses the whole text into a DOM first), which gets the process
    # OOM-killed on Render's 512 MB free tier. Same model, ~4x lower peak.
    booster.load_model(str(MODEL_DIR / "model.ubj"))
    with open(MODEL_DIR / "feature_metadata.json") as f:
        metadata = json.load(f)
    return booster, metadata


@lru_cache
def _load_traffic() -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """Typical traffic per airport x weekday x local hour, as dense arrays
    (airport, 7, 24) — built once from ml/src/build_features.py's table."""
    clim = pd.read_parquet(MODEL_DIR / "traffic_climatology.parquet")
    codes = sorted(clim["iata"].unique())
    index = {c: i for i, c in enumerate(codes)}
    tables = {}
    for col in TRAFFIC_COLUMNS:
        arr = np.full((len(codes), 7, 24), np.nan, dtype=np.float32)
        arr[clim["iata"].map(index).to_numpy(), clim["DayOfWeek"].to_numpy() - 1, clim["hour"].to_numpy()] = clim[col].to_numpy()
        tables[col] = arr
    return index, tables


@lru_cache
def _load_performance() -> dict[tuple[str, str], float]:
    clim = pd.read_parquet(MODEL_DIR / "performance_climatology.parquet")
    return {(a, i): r for a, i, r in zip(clim["airline"], clim["iata"], clim["ontime_rate"])}


@lru_cache
def _load_routes() -> dict[tuple[str, str], tuple[float, float, int]]:
    r = pd.read_parquet(MODEL_DIR / "route_reference.parquet")
    return {
        (o, d): (float(dist), float(el), int(tz))
        for o, d, dist, el, tz in zip(r["origin"], r["dest"], r["distance_miles"], r["elapsed_minutes"], r["tz_offset_min"])
    }


@lru_cache
def _load_calendar() -> dict[str, tuple[str, float, int]]:
    cal = pd.read_csv(MODEL_DIR / "calendar_features.csv")
    return {
        d: (name, float("nan") if pd.isna(off) else float(off), int(lw))
        for d, name, off, lw in zip(cal["date"], cal["holiday_name"], cal["holiday_offset"], cal["long_weekend"])
    }


@lru_cache
def _load_live() -> tuple[xgb.Booster, dict] | None:
    """The live-mode add-on (ml/src/train_live.py). It corrects the main model's
    raw scores, so it is only used with the exact main model it was trained on."""
    model_path, meta_path = MODEL_DIR / "model_live.ubj", MODEL_DIR / "feature_metadata_live.json"
    if not (model_path.exists() and meta_path.exists()):
        return None
    with open(meta_path) as f:
        metadata = json.load(f)
    digest = hashlib.sha256()
    with open(MODEL_DIR / "model.ubj", "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != metadata["main_model_sha256"]:
        logging.getLogger("uvicorn.error").warning(
            "live: add-on was trained for a different main model; live mode is off (re-run train_live.py)"
        )
        return None
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    return booster, metadata


def _live_data(req: PredictRequest) -> live.LiveResult | None:
    if not (req.flight_number and live.enabled() and _load_live()):
        return None
    airline, origin, dest = req.airline.upper(), req.origin.upper(), req.dest.upper()
    # Only pay for flights that exist in the schedule, not for whatever is typed.
    ref = load_schedule_reference()
    if ref[(ref["airline"] == airline) & (ref["flight_number"] == req.flight_number)
           & (ref["origin"] == origin) & (ref["dest"] == dest)].empty:
        return None
    timezone = known_timezone(origin)
    if timezone is None:
        return None
    departure = datetime.fromisoformat(req.scheduled_departure).replace(tzinfo=None)
    try:
        return live.lookup(airline, req.flight_number, origin, dest, departure, timezone)
    except Exception:  # live data is a bonus; it must never break a prediction
        logging.getLogger("uvicorn.error").exception("live: lookup failed")
        return None


@lru_cache
def _load_posted_delay() -> dict | None:
    """Arrival-bucket shares by departure delay (ml/src/build_posted_delay.py)."""
    path = MODEL_DIR / "posted_delay.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _apply_departure_delay(probs: np.ndarray, delay: int | None, elapsed: float) -> tuple[np.ndarray, bool]:
    """Once a departure delay is known or posted, never read less pessimistic
    than flights that left that late: at every threshold (15+, 30+, 60+, 120+
    minutes) take the higher of the model's share and history's. Returns the
    probabilities and whether the delay was big enough to count."""
    table = _load_posted_delay()
    if table is None or delay is None or delay < table["delay_edges"][0]:
        return probs, False
    i = bisect_right(table["delay_edges"], delay) - 1
    j = max(bisect_right(table["elapsed_edges"], elapsed) - 1, 0)
    history = np.array(table["probabilities"][i][j])
    at_least = lambda p: np.cumsum(p[::-1])[::-1]
    share = np.maximum(at_least(probs), at_least(history))
    share[0] = 1.0
    out = np.clip(share - np.append(share[1:], 0.0), 0.0, 1.0)
    return out / out.sum(), True


def warm_up():
    """Call once at startup so the first real request isn't the one paying
    the model/metadata/climatology load cost."""
    _load()
    _load_live()
    _load_posted_delay()
    _load_traffic()
    _load_performance()
    _load_routes()
    _load_calendar()


def get_supported_airlines() -> list[str]:
    _, metadata = _load()
    return metadata["category_maps"]["Reporting_Airline"]


def _traffic_lookup(iata: str, dow: int, hour: int) -> dict[str, float] | None:
    index, tables = _load_traffic()
    i = index.get(iata)
    if i is None:
        return None
    return {col: float(tables[col][i, dow - 1, hour]) for col in TRAFFIC_COLUMNS}


def _estimate_route(origin: str, dest: str) -> tuple[tuple[float, float, int], bool]:
    """(distance miles, scheduled elapsed minutes, time-zone shift minutes), and
    whether it came from real schedule data. Routes never seen in training get
    a great-circle estimate (cruise ~480 mph plus 30 min of taxi/climb), with
    the time-zone shift guessed from longitude."""
    known = _load_routes().get((origin, dest))
    if known is not None:
        return known, True
    try:
        (lat1, lon1), (lat2, lon2) = get_lat_lon(origin), get_lat_lon(dest)
    except KeyError:
        return (0.0, 0.0, 0), False
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    miles = 3958.8 * 2 * math.asin(math.sqrt(a))
    return (miles, 30 + miles / 8.0, int(round((lon2 - lon1) / 15.0)) * 60), False


def _apply_prior_correction(raw_probs: np.ndarray, class_priors: list[float]) -> np.ndarray:
    """Mirrors ml/src/train.py's apply_prior_correction (reimplemented rather
    than imported, since the backend ships independently of ml/).

    The model trains with balanced class weights, so its raw softmax behaves as
    if every delay bucket were equally common and wildly overstates rare ones
    (raw outputs implied ~74% chance of 15+ min late for the average flight vs
    a true ~20%). Scaling by the real-world class frequencies and
    renormalizing undoes that; see the NOTE in ml/src/train.py for the
    measurements."""
    corrected = raw_probs * np.asarray(class_priors, dtype=float)
    return corrected / corrected.sum()


def _build_feature_row(req: PredictRequest, metadata: dict) -> tuple[pd.DataFrame, str, list[str]]:
    dep_dt = datetime.fromisoformat(req.scheduled_departure)
    origin = req.origin.upper()
    dest = req.dest.upper()
    airline = req.airline.upper()
    extra_caveats: list[str] = []

    # Trip-specific inputs a request doesn't carry: derive them from the route's
    # schedule history. Arrival is expressed in the destination's local time.
    (distance, elapsed, tz_shift), route_known = _estimate_route(origin, dest)
    if not route_known:
        extra_caveats.append(f"No scheduled flights on {origin}-{dest} in the data; distance and duration are estimated.")
    arr_dt = dep_dt + timedelta(minutes=elapsed + tz_shift)
    dep_dow, arr_dow = dep_dt.isoweekday(), arr_dt.isoweekday()

    origin_weather, weather_source = get_weather(origin, dep_dt)
    dest_weather, _ = get_weather(dest, arr_dt)

    holiday_name, holiday_offset, long_weekend = _load_calendar().get(dep_dt.date().isoformat(), ("none", float("nan"), 0))
    origin_traffic = _traffic_lookup(origin, dep_dow, dep_dt.hour) or {}
    dest_traffic = _traffic_lookup(dest, arr_dow, arr_dt.hour) or {}

    row = {
        "Reporting_Airline": airline,
        "Origin": origin,
        "Dest": dest,
        "sched_dep_hour": dep_dt.hour,
        "sched_arr_hour": arr_dt.hour,
        "DayOfWeek": dep_dow,
        "Month": dep_dt.month,
        "Distance": distance if route_known or distance else None,
        "CRSElapsedTime": elapsed if route_known or elapsed else None,
        "origin_hourly_traffic": origin_traffic.get("avg_dep_traffic"),
        "dest_hourly_traffic": dest_traffic.get("avg_arr_traffic"),
        "origin_ops": origin_traffic.get("ops"),
        "origin_ops_3h": origin_traffic.get("ops_3h"),
        "origin_util": origin_traffic.get("util"),
        "dest_ops": dest_traffic.get("ops"),
        "dest_ops_3h": dest_traffic.get("ops_3h"),
        "dest_util": dest_traffic.get("util"),
        "rolling_ontime_rate": _load_performance().get((airline, origin)),
        "holiday_name": holiday_name,
        "holiday_offset": holiday_offset,
        "long_weekend": long_weekend,
    }
    for v in WEATHER_FEATURES:
        row[f"origin_{v}"] = origin_weather.get(v)
        row[f"dest_{v}"] = dest_weather.get(v)

    df = pd.DataFrame([row])

    for col, categories in metadata["category_maps"].items():
        df[col] = pd.Categorical(df[col], categories=categories)

    for col in metadata["numeric_cols"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        if col not in NAN_IS_MEANINGFUL:
            # Unknown value (airport without data, API gap...): fall back to the
            # training median. A real 0 stays 0 — only missing values are imputed.
            df[col] = df[col].fillna(metadata["numeric_medians"].get(col))

    return df[metadata["feature_order"]], weather_source, extra_caveats


def predict(req: PredictRequest) -> PredictResponse:
    booster, metadata = _load()
    features, weather_source, extra_caveats = _build_feature_row(req, metadata)

    dmatrix = xgb.DMatrix(features, enable_categorical=True)
    raw_probs = booster.predict(dmatrix)[0]  # shape (5,) for multi:softprob, single row
    class_priors = metadata["class_priors"]
    probs = _apply_prior_correction(raw_probs, class_priors)

    live_info, live_notes = None, []
    found = _live_data(req)
    if found is not None:
        live_notes = found.notes
        without_live = probs
        if found.chain is not None:
            add_on, add_on_meta = _load_live()
            lead = min(max(found.lead_hours, add_on_meta["min_lead_hours"]), add_on_meta["max_lead_hours"])
            row = pd.DataFrame([{**found.chain, "lead_hours": lead}])[add_on_meta["feature_order"]].astype("float32")
            margins = booster.predict(dmatrix, output_margin=True)
            corrected = add_on.predict(xgb.DMatrix(row, base_margin=margins))[0]
            probs = _apply_prior_correction(corrected, class_priors)
        elapsed = float(features["CRSElapsedTime"].iloc[0])
        probs, delay_counted = _apply_departure_delay(probs, found.departure_delay, elapsed)
        if found.chain is not None or delay_counted:
            live_info = LiveInfo(
                inbound=found.inbound,
                inbound_checked=found.chain is not None,
                departed=found.departed,
                departure_delay_minutes=found.departure_delay,
                late_probability_without_live=round(float(1.0 - without_live[0]), 4),
            )

    bucket_labels = metadata["bucket_labels"]
    predicted_idx = int(np.argmax(probs))
    predicted_bucket = bucket_labels[predicted_idx]
    bucket_probability = float(probs[predicted_idx])
    bucket_probabilities = BucketProbabilities(**{label: round(float(p), 4) for label, p in zip(bucket_labels, probs)})

    caveats = live_notes + extra_caveats
    if weather_source == "historical_average":
        caveats.append(
            "Forecast unavailable this far out; using seasonal average weather for this route/date."
        )
    if req.origin.upper() not in metadata["category_maps"]["Origin"]:
        caveats.append(f"Origin airport '{req.origin}' was not in the training data; prediction may be less reliable.")
    if req.dest.upper() not in metadata["category_maps"]["Dest"]:
        caveats.append(f"Destination airport '{req.dest}' was not in the training data; prediction may be less reliable.")
    if req.airline.upper() not in metadata["category_maps"]["Reporting_Airline"]:
        caveats.append(f"Airline '{req.airline}' was not in the training data; prediction may be less reliable.")

    return PredictResponse(
        predicted_bucket=predicted_bucket,
        bucket_probability=round(bucket_probability, 4),
        bucket_probabilities=bucket_probabilities,
        late_probability=round(float(1.0 - probs[0]), 4),
        typical_late_probability=round(float(1.0 - class_priors[0]), 4),
        weather_source=weather_source,
        model_version=f"{MODEL_VERSION}+live" if live_info else MODEL_VERSION,
        caveats=caveats,
        live=live_info,
    )

"""Weather lookups for the /predict endpoint.

Addresses the training/inference weather gap: historical weather (used at
training time) doesn't exist for a flight scheduled next week. If the
scheduled time is within Open-Meteo's ~16-day forecast horizon, fetch a real
forecast. Otherwise (the common case — most flights are booked weeks/months
out), fall back to precomputed seasonal climatology by airport + month, and flag the response with a caveat so the app can be honest about
reduced accuracy rather than presenting false precision.

The model's weather inputs are DERIVED from raw hourly variables (dew-point
spread, wind direction as sin/cos, thunderstorm/fog/freezing flags from the
WMO weather code). `derive_features` mirrors ml/src/weather_features.py — the
backend ships independently of ml/, so ml/tests/test_serving_parity.py checks
the two agree. Change both together.
"""

from __future__ import annotations

import math
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
import requests

from .airports import get_lat_lon

CLIMATOLOGY_PATH = Path(__file__).resolve().parent / "model" / "weather_climatology.parquet"
FORECAST_API = "https://api.open-meteo.com/v1/forecast"
FORECAST_HORIZON_DAYS = 16

# Raw hourly variables requested from the forecast API (same names as the
# archive API the model was trained on).
RAW_VARS = [
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "cloud_cover_low",
    "temperature_2m",
    "dew_point_2m",
    "pressure_msl",
    "snow_depth",
    "wind_direction_10m",
    "weather_code",
]
# Model-facing features, in the same order as ml/src/common.py WEATHER_FEATURES.
WEATHER_FEATURES = [
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "cloud_cover_low",
    "temperature_2m",
    "dewpoint_spread",
    "pressure_msl",
    "snow_depth",
    "wind_dir_sin",
    "wind_dir_cos",
    "thunder",
    "fog",
    "freezing_precip",
]
_PASSTHROUGH = [
    "precipitation", "rain", "snowfall", "wind_speed_10m", "wind_gusts_10m",
    "cloud_cover", "cloud_cover_low", "temperature_2m", "pressure_msl", "snow_depth",
]

_forecast_cache: dict[tuple[str, str, int], tuple[float, dict]] = {}
_CACHE_TTL_SECONDS = 3600
_timezones: dict[str, str] = {}


def known_timezone(iata: str) -> str | None:
    """IANA time zone of an airport, as reported by any forecast fetched for it."""
    return _timezones.get(iata)


def derive_features(raw: dict) -> dict:
    """Raw hourly variables -> the model's weather features (None = unknown)."""
    out = {v: raw.get(v) for v in _PASSTHROUGH}

    t, dew = raw.get("temperature_2m"), raw.get("dew_point_2m")
    out["dewpoint_spread"] = None if t is None or dew is None else t - dew

    direction = raw.get("wind_direction_10m")
    if direction is None:
        out["wind_dir_sin"] = out["wind_dir_cos"] = None
    else:
        out["wind_dir_sin"] = math.sin(math.radians(direction))
        out["wind_dir_cos"] = math.cos(math.radians(direction))

    code = raw.get("weather_code")
    if code is None:
        out["thunder"] = out["fog"] = out["freezing_precip"] = None
    else:
        out["thunder"] = 1.0 if code >= 95 else 0.0
        out["fog"] = 1.0 if code in (45, 48) else 0.0
        out["freezing_precip"] = 1.0 if code in (56, 57, 66, 67) else 0.0
    return out


@lru_cache
def load_climatology() -> pd.DataFrame:
    return pd.read_parquet(CLIMATOLOGY_PATH).set_index(["iata", "month"]).sort_index()


def _fetch_forecast(iata: str, target_dt: datetime) -> dict:
    cache_key = (iata, target_dt.date().isoformat(), target_dt.hour)
    now = time.time()
    cached = _forecast_cache.get(cache_key)
    if cached and now - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]

    lat, lon = get_lat_lon(iata)
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(RAW_VARS),
        "timezone": "auto",
        "start_date": target_dt.date().isoformat(),
        "end_date": target_dt.date().isoformat(),
    }
    resp = requests.get(FORECAST_API, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("timezone"):
        _timezones[iata] = payload["timezone"]
    hourly = payload["hourly"]

    times = hourly["time"]
    target_iso_hour = target_dt.strftime("%Y-%m-%dT%H:00")
    if target_iso_hour in times:
        idx = times.index(target_iso_hour)
    else:
        idx = min(range(len(times)), key=lambda i: abs(i - target_dt.hour))

    result = derive_features({v: hourly[v][idx] for v in RAW_VARS if v in hourly})
    _forecast_cache[cache_key] = (now, result)
    return result


def _climatology_lookup(iata: str, month: int) -> dict:
    clim = load_climatology()
    try:
        row = clim.loc[(iata, month)]
    except KeyError:
        return {v: None for v in WEATHER_FEATURES}
    return {v: float(row[v]) for v in WEATHER_FEATURES}


def get_weather(iata: str, target_dt: datetime) -> tuple[dict, Literal["forecast", "historical_average"]]:
    """target_dt is local wall-clock time AT `iata` (no offset)."""
    # The request's local time is compared against the server's own (likely UTC)
    # clock — a +/-1 day skew is expected depending on the airport's timezone
    # relative to the server, so tolerate it rather than incorrectly falling
    # back to climatology for a flight that's actually within the forecast horizon.
    days_out = (target_dt.date() - datetime.now().date()).days
    if -1 <= days_out <= FORECAST_HORIZON_DAYS:
        try:
            return _fetch_forecast(iata, target_dt), "forecast"
        except requests.RequestException:
            pass  # fall through to climatology if the forecast API is unavailable
    return _climatology_lookup(iata, target_dt.month), "historical_average"

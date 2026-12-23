"""Turn raw hourly weather variables into the per-airport features the model uses.

The same derivation exists in backend/app/weather.py (`derive_features`), since
the backend ships independently of ml/. ml/tests/test_serving_parity.py checks
the two stay identical — change both together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import WEATHER_FEATURES

THUNDER_CODES_MIN = 95  # WMO 95-99: thunderstorm (with or without hail)
FOG_CODES = (45, 48)  # fog, depositing rime fog
FREEZING_PRECIP_CODES = (56, 57, 66, 67)  # freezing drizzle / freezing rain


def derive_weather_features(raw: pd.DataFrame) -> pd.DataFrame:
    """raw: hourly rows with the columns of common.WEATHER_HOURLY_VARS.
    Returns a frame with exactly common.WEATHER_FEATURES (same index)."""
    out = pd.DataFrame(index=raw.index)
    for col in ("precipitation", "rain", "snowfall", "wind_speed_10m", "wind_gusts_10m",
                "cloud_cover", "cloud_cover_low", "temperature_2m", "pressure_msl", "snow_depth"):
        out[col] = raw[col]
    out["dewpoint_spread"] = raw["temperature_2m"] - raw["dew_point_2m"]

    radians = np.deg2rad(raw["wind_direction_10m"])
    out["wind_dir_sin"] = np.sin(radians)
    out["wind_dir_cos"] = np.cos(radians)

    code = raw["weather_code"]
    known = code.notna()
    out["thunder"] = (code >= THUNDER_CODES_MIN).astype(float).where(known)
    out["fog"] = code.isin(FOG_CODES).astype(float).where(known)
    out["freezing_precip"] = code.isin(FREEZING_PRECIP_CODES).astype(float).where(known)
    return out[WEATHER_FEATURES]

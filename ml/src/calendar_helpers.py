"""Join the date-keyed holiday table (build_calendar.py) onto a flights frame."""

from __future__ import annotations

import pandas as pd

from common import CALENDAR_PATH


def load_calendar() -> pd.DataFrame:
    if not CALENDAR_PATH.exists():
        raise RuntimeError(f"{CALENDAR_PATH} missing — run build_calendar.py first.")
    cal = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
    cal["holiday_offset"] = cal["holiday_offset"].astype("float32")
    cal["long_weekend"] = cal["long_weekend"].astype("int8")
    return cal.rename(columns={"date": "FlightDate"})


def attach_calendar(df: pd.DataFrame) -> pd.DataFrame:
    cal = load_calendar()
    out = df.merge(cal, on="FlightDate", how="left")
    missing = out["holiday_name"].isna().sum()
    if missing:
        raise RuntimeError(f"{missing:,} flights fall outside the calendar table's date range — widen build_calendar.py")
    return out

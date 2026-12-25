"""IANA time zone of every airport in airports.csv, for live mode.

A fixed table, so that knowing what time it is at the origin never depends on a
weather request succeeding. Re-run when airports.csv gains an airport.

    python build_airport_timezones.py     # writes ml/data/airport_timezones.csv
"""

from __future__ import annotations

import sys
import time

import pandas as pd
import requests

from common import AIRPORTS_CSV, ML_ROOT

TIMEZONES_PATH = ML_ROOT / "data" / "airport_timezones.csv"
BATCH = 100


def main():
    airports = pd.read_csv(AIRPORTS_CSV)
    zones = []
    for i in range(0, len(airports), BATCH):
        part = airports.iloc[i : i + BATCH]
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": ",".join(f"{v:.4f}" for v in part["lat"]),
                "longitude": ",".join(f"{v:.4f}" for v in part["lon"]),
                "hourly": "temperature_2m",
                "forecast_days": 1,
                "timezone": "auto",
            },
            timeout=60,
        )
        resp.raise_for_status()
        replies = resp.json()
        replies = replies if isinstance(replies, list) else [replies]
        assert len(replies) == len(part)
        zones += [r["timezone"] for r in replies]
        time.sleep(2)
    airports.assign(timezone=zones)[["iata", "timezone"]].to_csv(TIMEZONES_PATH, index=False)
    print(f"wrote {TIMEZONES_PATH} ({len(zones)} airports)")
    print(pd.Series(zones).value_counts().to_string())


if __name__ == "__main__":
    sys.exit(main())

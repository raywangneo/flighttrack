"""Build ml/data/airports.csv (trimmed OurAirports lookup for IATA codes that
actually appear in the downloaded BTS months) and fetch historical hourly
weather for each of those airports from Open-Meteo's free Historical
Weather API.

Incremental and resumable: each airport's weather lives in
ml/data/raw/weather/<IATA>.parquet. For every airport this fetches only the
dates it's still missing (the whole range for a new airport, just the tail
for one that already has history), merges them into the existing file, and
saves immediately. So extending the dataset with new months is cheap, and a
rate-limit interruption can simply be re-run — finished airports are skipped.

Requests are one airport at a time: large multi-airport, multi-year requests
to this endpoint triggered persistent 429 rate limiting.
"""

from __future__ import annotations

import argparse
import io
import time

import pandas as pd
import requests

from common import (
    AIRPORT_CODE_ALIASES,
    AIRPORTS_CSV,
    HTTP_HEADERS,
    PROCESSED_DIR,
    WEATHER_HOURLY_VARS,
    WEATHER_RAW_DIR,
)

OURAIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
REQUEST_SLEEP_SECONDS = 3
# The API has rate-limited us in bursts that took several minutes to clear, so
# be patient: with the 300s cap this waits up to ~25 minutes before giving up,
# and a re-run resumes where it stopped.
MAX_RETRIES = 8
MAX_BACKOFF_SECONDS = 300


def collect_iata_codes() -> list[str]:
    codes: set[str] = set()
    for path in sorted(PROCESSED_DIR.glob("bts_*.parquet")):
        df = pd.read_parquet(path, columns=["Origin", "Dest"])
        codes.update(df["Origin"].unique())
        codes.update(df["Dest"].unique())
    # Retired codes (see AIRPORT_CODE_ALIASES) map to their current code.
    codes = {AIRPORT_CODE_ALIASES.get(c, c) for c in codes}
    if not codes:
        raise RuntimeError(
            "No bts_*.parquet files found in ml/data/processed/ — run download_bts.py first."
        )
    return sorted(codes)


def build_airports_csv(iata_codes: list[str]) -> pd.DataFrame:
    print(f"fetching OurAirports reference data for {len(iata_codes)} airports...")
    resp = requests.get(OURAIRPORTS_URL, headers=HTTP_HEADERS, timeout=60)
    resp.raise_for_status()
    all_airports = pd.read_csv(io.StringIO(resp.text), low_memory=False)

    trimmed = all_airports[all_airports["iata_code"].isin(iata_codes)][
        ["iata_code", "latitude_deg", "longitude_deg", "iso_region", "municipality"]
    ].rename(
        columns={
            "iata_code": "iata",
            "latitude_deg": "lat",
            "longitude_deg": "lon",
        }
    )
    trimmed = trimmed.drop_duplicates(subset="iata")

    missing = set(iata_codes) - set(trimmed["iata"])
    if missing and AIRPORTS_CSV.exists():
        # The reference dataset occasionally drops or recodes an airport (this
        # is how PBI vanished). Don't let the app lose an airport it already
        # knows about: keep its previously-saved row.
        previous = pd.read_csv(AIRPORTS_CSV)
        kept = previous[previous["iata"].isin(missing)]
        if len(kept):
            print(f"  keeping {len(kept)} airport(s) from the previous airports.csv that OurAirports no longer lists: "
                  f"{sorted(kept['iata'])}")
            trimmed = pd.concat([trimmed, kept[trimmed.columns]], ignore_index=True)
        missing -= set(kept["iata"])
    if missing:
        print(f"  warning: {len(missing)} IATA codes not found in OurAirports: {sorted(missing)}")

    AIRPORTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    trimmed.to_csv(AIRPORTS_CSV, index=False)
    print(f"  wrote {AIRPORTS_CSV} ({len(trimmed)} airports)")
    return trimmed


def fetch_range(lat: float, lon: float, start_date: str, end_date: str, variables: list[str] | None = None) -> pd.DataFrame:
    """Hourly weather for one location over [start_date, end_date] (airport-local time)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(variables or WEATHER_HOURLY_VARS),
        "timezone": "auto",
    }
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(ARCHIVE_API, params=params, headers=HTTP_HEADERS, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as exc:
            wait = min(10 * (2**attempt), MAX_BACKOFF_SECONDS)
            print(f"  {type(exc).__name__}, retrying in {wait}s (attempt {attempt + 1}/{MAX_RETRIES})...", flush=True)
            time.sleep(wait)
            continue
        if resp.status_code == 429:
            wait = float(resp.headers.get("Retry-After", 0)) or min(10 * (2**attempt), MAX_BACKOFF_SECONDS)
            print(f"  429 rate-limited, backing off {wait:.0f}s (attempt {attempt + 1}/{MAX_RETRIES})...", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        break
    else:
        raise RuntimeError(f"Gave up after {MAX_RETRIES} retries (rate limiting or network errors)")

    df = pd.DataFrame(resp.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def update_airport(iata: str, lat: float, lon: float, start_date: str, end_date: str) -> str:
    """Bring one airport's weather file up to end_date. Returns a status string."""
    path = WEATHER_RAW_DIR / f"{iata}.parquet"
    end_ts = pd.Timestamp(end_date)

    existing = pd.read_parquet(path) if path.exists() else None

    # New variables were added to WEATHER_HOURLY_VARS after this file was saved:
    # fetch just those columns over the file's whole existing range and join them
    # on, so old data isn't re-downloaded for variables we already have.
    backfilled = ""
    if existing is not None and len(existing):
        missing_vars = [v for v in WEATHER_HOURLY_VARS if v not in existing.columns]
        if missing_vars:
            extra = fetch_range(
                lat, lon,
                existing["time"].min().strftime("%Y-%m-%d"),
                existing["time"].max().strftime("%Y-%m-%d"),
                variables=missing_vars,
            )
            existing = existing.merge(extra, on="time", how="left")
            existing = existing[["time"] + WEATHER_HOURLY_VARS]
            existing.to_parquet(path, index=False)
            backfilled = f"backfilled {len(missing_vars)} new variables; "
            time.sleep(REQUEST_SLEEP_SECONDS)

    fetch_from = start_date
    if existing is not None and len(existing):
        last_have = existing["time"].max()
        if last_have.normalize() >= end_ts:
            return f"{backfilled}up to date" if backfilled else "up to date"
        fetch_from = (last_have.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    new = fetch_range(lat, lon, fetch_from, end_date)
    merged = new if existing is None else pd.concat([existing, new], ignore_index=True)
    merged = merged.drop_duplicates(subset="time").sort_values("time").reset_index(drop=True)

    WEATHER_RAW_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(path, index=False)
    return f"{backfilled}+{len(new)} rows from {fetch_from} (now {len(merged)})"


def download_weather(start_date: str, end_date: str) -> None:
    iata_codes = collect_iata_codes()
    airports = build_airports_csv(iata_codes)

    total = len(airports)
    print(f"updating weather for {total} airports through {end_date}...", flush=True)
    for n, row in enumerate(airports.itertuples(index=False), start=1):
        status = update_airport(row.iata, row.lat, row.lon, start_date, end_date)
        print(f"[{n}/{total}] {row.iata}: {status}", flush=True)
        if not status.endswith("up to date"):
            time.sleep(REQUEST_SLEEP_SECONDS)  # be polite to the free API


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start-date", required=True,
        help="YYYY-MM-DD; used only for airports with no weather file yet",
    )
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD; archive data lags ~5 days behind today")
    args = parser.parse_args()

    download_weather(args.start_date, args.end_date)

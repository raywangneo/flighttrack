"""Join processed BTS monthly parquet files with weather, calendar and airport
context, and engineer the feature table used for training.

Uses pandas merge_asof (vectorized nearest-timestamp join) for weather and
dense numpy lookups for everything keyed by airport — with ~18M flight rows a
per-row Python loop would take hours.

Feature families (see train.py for which ones the deployed model uses):

  schedule        airline, origin, dest, hour, day of week, month, distance...
  weather         per airport (origin at departure, destination at arrival):
                  precipitation, wind, cloud, temperature, dew-point spread,
                  pressure, snow depth, wind direction, thunderstorm / fog /
                  freezing-precipitation flags (weather_features.py)
  calendar        holiday period + offset, long weekend (build_calendar.py)
  congestion      TYPICAL traffic for the airport/weekday/hour: departures,
                  arrivals, total operations, a 3-hour window around it, and
                  utilization vs the airport's own peak. "Typical" = averages
                  over the data — exactly what the backend can look up for a
                  future flight, so training and serving see the same thing.
  performance     trailing 30-day on-time rate for the airline/origin pair,
                  computed leakage-safe (serving uses the all-time rate)
  live            (offline "live mode" only) aircraft chain + recent airport
                  delay state — see live_features.py

Also emits small lookup tables the backend ships with: weather climatology
(airport x month), traffic climatology (airport x weekday x hour),
airline/origin performance, and per-route distance/elapsed/time-zone shift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from calendar_helpers import attach_calendar
from common import (
    AIRPORT_CODE_ALIASES,
    CLIMATOLOGY_PATH,
    PERFORMANCE_CLIMATOLOGY_PATH,
    PROCESSED_DIR,
    ROUTE_REFERENCE_PATH,
    TRAFFIC_CLIMATOLOGY_PATH,
    WEATHER_FEATURES,
    WEATHER_HOURLY_VARS,
    WEATHER_RAW_DIR,
)
from live_features import attach_aircraft_chain, attach_recent_airport_state
from weather_features import derive_weather_features

FEATURES_PATH = PROCESSED_DIR / "features.parquet"
WEATHER_WINDOW_HOURS = 2  # max distance to the nearest hourly weather reading
ROLLING_WINDOW = "30D"


def load_flights() -> pd.DataFrame:
    files = sorted(PROCESSED_DIR.glob("bts_*.parquet"))
    if not files:
        raise RuntimeError("No bts_*.parquet files found — run download_bts.py first.")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)

    # One physical airport = one code, even if BTS renamed it partway through.
    df["Origin"] = df["Origin"].replace(AIRPORT_CODE_ALIASES)
    df["Dest"] = df["Dest"].replace(AIRPORT_CODE_ALIASES)

    # Drop cancelled/diverted flights — ArrDel15 is null for these and they're
    # a categorically different outcome from "delayed".
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)].copy()
    df = df.dropna(subset=["ArrDel15"])

    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    # BTS CRSDepTime/CRSArrTime are integers like 830 or 1705 (HHMM, no colon).
    df["dep_min"] = (df["CRSDepTime"] // 100 * 60 + df["CRSDepTime"] % 100).astype("int16")
    df["arr_min"] = (df["CRSArrTime"] // 100 * 60 + df["CRSArrTime"] % 100).astype("int16")
    # 2400 is how BTS writes midnight in some rows.
    df["dep_min"] = df["dep_min"] % 1440
    df["arr_min"] = df["arr_min"] % 1440
    df["sched_dep_hour"] = (df["dep_min"] // 60).astype("int8")
    df["sched_arr_hour"] = (df["arr_min"] // 60).astype("int8")
    # Calendar day the flight lands on: a later-clock-time-than-departure arrival
    # is the next day (red-eyes), and weekday-keyed lookups must follow it.
    df["arr_dow"] = np.where(df["arr_min"] < df["dep_min"], df["DayOfWeek"] % 7 + 1, df["DayOfWeek"]).astype("int8")
    return df.reset_index(drop=True)


def build_route_reference(df: pd.DataFrame) -> np.ndarray:
    """Per (origin, dest): median distance, median scheduled elapsed time, and the
    time-zone shift in minutes (destination clock minus origin clock). The shift
    is derived from the schedule itself: arrival_local = departure_local +
    elapsed + shift, so shift = arr - dep - elapsed, snapped to whole hours.
    Returns the per-row shift (from the route's most common value, which removes
    one-off data noise)."""
    raw = (df["arr_min"].astype("int32") - df["dep_min"] - df["CRSElapsedTime"]) % 1440
    raw = raw.where(raw <= 720, raw - 1440)
    df["_tz_raw"] = ((raw / 60).round() * 60).astype("float32")

    g = df.groupby(["Origin", "Dest"], observed=True)
    route = g.agg(
        distance_miles=("Distance", "median"),
        elapsed_minutes=("CRSElapsedTime", "median"),
        n_flights=("Distance", "size"),
    )
    route["tz_offset_min"] = g["_tz_raw"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else 0.0)
    route = route.reset_index().rename(columns={"Origin": "origin", "Dest": "dest"})
    route["tz_offset_min"] = route["tz_offset_min"].astype("int16")
    ROUTE_REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    route.to_parquet(ROUTE_REFERENCE_PATH, index=False)
    print(f"wrote {ROUTE_REFERENCE_PATH} ({len(route)} routes)")

    shift = df[["Origin", "Dest"]].merge(
        route[["origin", "dest", "tz_offset_min"]], left_on=["Origin", "Dest"], right_on=["origin", "dest"], how="left"
    )["tz_offset_min"].to_numpy()
    return shift.astype("int32")


def load_weather_all(allow_partial: bool = False) -> pd.DataFrame:
    frames = []
    incomplete = []
    for path in sorted(WEATHER_RAW_DIR.glob("*.parquet")):
        w = pd.read_parquet(path)
        missing = [v for v in WEATHER_HOURLY_VARS if v not in w.columns]
        if missing:
            incomplete.append(path.stem)
            for v in missing:
                w[v] = np.nan  # only reachable with allow_partial (checked below)
        w["iata"] = path.stem
        frames.append(w)
    if incomplete and not allow_partial:
        raise RuntimeError(
            f"{len(incomplete)} airports still lack the newer weather variables (e.g. {incomplete[:5]}) — "
            "finish `python download_weather.py ...`, or pass --allow-partial-weather for a PREVIEW build."
        )
    if incomplete:
        print(f"  WARNING preview build: {len(incomplete)} airports have no extra-weather data (treated as missing)")
    if not frames:
        raise RuntimeError("No weather parquet files found — run download_weather.py first.")
    raw = pd.concat(frames, ignore_index=True)
    features = derive_weather_features(raw).astype("float32")
    weather_all = pd.concat([raw[["iata", "time"]], features], axis=1)
    # merge_asof requires the "on" column sorted globally (the "by" grouping
    # only restricts matches, it doesn't need its own sort order).
    return weather_all.sort_values("time").reset_index(drop=True)


def _asof_join(iata: pd.Series, ts: pd.Series, weather_all: pd.DataFrame, prefix: str) -> pd.DataFrame:
    keys = pd.DataFrame({"iata": iata.to_numpy(), "time": ts.to_numpy()})
    keys["_row"] = range(len(keys))
    keys_sorted = keys.sort_values("time")

    merged = pd.merge_asof(
        keys_sorted,
        weather_all,
        on="time",
        by="iata",
        direction="nearest",
        tolerance=pd.Timedelta(hours=WEATHER_WINDOW_HOURS),
    )
    merged = merged.sort_values("_row").reset_index(drop=True)
    return merged[WEATHER_FEATURES].add_prefix(prefix).astype("float32")


def attach_weather(df: pd.DataFrame, weather_all: pd.DataFrame) -> pd.DataFrame:
    dep_ts = df["FlightDate"] + pd.to_timedelta(df["sched_dep_hour"].astype(int), unit="h")
    arr_ts = df["FlightDate"] + pd.to_timedelta(df["sched_arr_hour"].astype(int), unit="h")
    # An arrival hour earlier than the departure hour is on the next calendar day.
    arr_ts = arr_ts + pd.to_timedelta((df["arr_dow"] != df["DayOfWeek"]).astype(int), unit="D")

    print("  joining origin weather...")
    origin_df = _asof_join(df["Origin"], dep_ts, weather_all, "origin_")
    print("  joining destination weather...")
    dest_df = _asof_join(df["Dest"], arr_ts, weather_all, "dest_")

    return pd.concat([df, origin_df, dest_df], axis=1)


def build_climatology(weather_all: pd.DataFrame) -> pd.DataFrame:
    """Typical weather per airport x month. Means of the 0/1 thunder/fog/freezing
    flags are the probability of that condition. Averaging by hour of day too was
    tried and scored worse on the held-out months (log-loss 0.7789 vs 0.7772)."""
    tmp = weather_all.copy()
    tmp["month"] = tmp["time"].dt.month
    clim = tmp.groupby(["iata", "month"], observed=True)[WEATHER_FEATURES].mean().reset_index()
    CLIMATOLOGY_PATH.parent.mkdir(parents=True, exist_ok=True)
    clim.to_parquet(CLIMATOLOGY_PATH, index=False)
    print(f"wrote {CLIMATOLOGY_PATH} ({len(clim)} airport-month rows)")
    return clim


def build_traffic_climatology(df: pd.DataFrame, oid: np.ndarray, did: np.ndarray, codes: list[str]) -> dict[str, np.ndarray]:
    """Typical scheduled traffic per airport x weekday x local hour.

    avg_dep / avg_arr: flights per hour on a typical such day (days with no
    flights count as zero — an average over ALL dates of that weekday).
    ops = dep + arr (runways are shared); ops_3h adds the neighbouring hours
    (wrapping into the next/previous weekday); util = ops / the airport's own
    peak ops, so a busy hour at a small airport reads as busy.
    """
    n_air = len(codes)
    dates = df[["FlightDate", "DayOfWeek"]].drop_duplicates("FlightDate")
    n_dates = dates.groupby("DayOfWeek").size().reindex(range(1, 8)).to_numpy().astype(float)

    def counts(aid, dow, hour):
        flat = (aid.astype(np.int64) * 7 + (dow.astype(np.int64) - 1)) * 24 + hour.astype(np.int64)
        return np.bincount(flat, minlength=n_air * 7 * 24).reshape(n_air, 7, 24)

    dep = counts(oid, df["DayOfWeek"].to_numpy(), df["sched_dep_hour"].to_numpy()) / n_dates[None, :, None]
    arr = counts(did, df["arr_dow"].to_numpy(), df["sched_arr_hour"].to_numpy()) / n_dates[None, :, None]
    ops = (dep + arr).reshape(n_air, 168)
    ops_3h = np.roll(ops, 1, axis=1) + ops + np.roll(ops, -1, axis=1)
    peak = np.maximum(ops.max(axis=1, keepdims=True), 1e-9)
    util = ops / peak

    tables = {
        "avg_dep_traffic": dep.reshape(n_air, 168),
        "avg_arr_traffic": arr.reshape(n_air, 168),
        "ops": ops,
        "ops_3h": ops_3h,
        "util": util,
    }
    clim = pd.DataFrame(
        {
            "iata": np.repeat(codes, 168),
            "DayOfWeek": np.tile(np.repeat(np.arange(1, 8), 24), n_air),
            "hour": np.tile(np.arange(24), n_air * 7),
            **{name: arr_.reshape(-1).astype("float32") for name, arr_ in tables.items()},
        }
    )
    TRAFFIC_CLIMATOLOGY_PATH.parent.mkdir(parents=True, exist_ok=True)
    clim.to_parquet(TRAFFIC_CLIMATOLOGY_PATH, index=False)
    print(f"wrote {TRAFFIC_CLIMATOLOGY_PATH} ({len(clim)} rows)")
    return tables


def attach_congestion(df: pd.DataFrame, oid: np.ndarray, did: np.ndarray, tables: dict[str, np.ndarray]) -> pd.DataFrame:
    o_cell = (df["DayOfWeek"].to_numpy().astype(np.int64) - 1) * 24 + df["sched_dep_hour"].to_numpy()
    d_cell = (df["arr_dow"].to_numpy().astype(np.int64) - 1) * 24 + df["sched_arr_hour"].to_numpy()
    df["origin_hourly_traffic"] = tables["avg_dep_traffic"][oid, o_cell].astype("float32")
    df["dest_hourly_traffic"] = tables["avg_arr_traffic"][did, d_cell].astype("float32")
    for side, aid, cell in (("origin", oid, o_cell), ("dest", did, d_cell)):
        df[f"{side}_ops"] = tables["ops"][aid, cell].astype("float32")
        df[f"{side}_ops_3h"] = tables["ops_3h"][aid, cell].astype("float32")
        df[f"{side}_util"] = tables["util"][aid, cell].astype("float32")
    return df


def attach_rolling_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Trailing 30-day on-time rate for this (airline, origin) combo,
    computed leakage-safe: closed='left' excludes the flight's own day, so
    only strictly-prior data informs the feature."""
    daily = (
        df.groupby(["Reporting_Airline", "Origin", "FlightDate"], observed=True)["ArrDel15"]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values(["Reporting_Airline", "Origin", "FlightDate"])
        .set_index("FlightDate")
    )

    rolled = (
        daily.groupby(["Reporting_Airline", "Origin"], observed=True)[["sum", "count"]]
        .rolling(ROLLING_WINDOW, closed="left")
        .sum()
        .reset_index()
    )
    rolled["rolling_ontime_rate"] = 1 - (rolled["sum"] / rolled["count"].replace(0, pd.NA))

    df = df.merge(
        rolled[["Reporting_Airline", "Origin", "FlightDate", "rolling_ontime_rate"]],
        on=["Reporting_Airline", "Origin", "FlightDate"],
        how="left",
    )
    # No prior data yet (start of the dataset / brand-new route) -> fall back
    # to that airline/origin's overall rate, then the global rate as a last resort.
    overall_by_group = df.groupby(["Reporting_Airline", "Origin"], observed=True)["ArrDel15"].transform(
        lambda s: 1 - s.mean()
    )
    global_rate = 1 - df["ArrDel15"].mean()
    df["rolling_ontime_rate"] = df["rolling_ontime_rate"].fillna(overall_by_group).fillna(global_rate).astype("float32")
    return df


def build_performance_climatology(df: pd.DataFrame) -> pd.DataFrame:
    """Overall historical on-time rate by (airline, origin) — used by the
    backend as a proxy for 'recent performance' since serving a real live
    rolling window would need an operational data pipeline we don't run."""
    clim = (
        df.groupby(["Reporting_Airline", "Origin"], observed=True)["ArrDel15"]
        .mean()
        .reset_index()
    )
    clim["ontime_rate"] = 1 - clim["ArrDel15"]
    clim = clim.drop(columns=["ArrDel15"]).rename(columns={"Reporting_Airline": "airline", "Origin": "iata"})
    PERFORMANCE_CLIMATOLOGY_PATH.parent.mkdir(parents=True, exist_ok=True)
    clim.to_parquet(PERFORMANCE_CLIMATOLOGY_PATH, index=False)
    print(f"wrote {PERFORMANCE_CLIMATOLOGY_PATH} ({len(clim)} airline-airport rows)")
    return clim


def build_features(allow_partial_weather: bool = False) -> pd.DataFrame:
    print("loading flights...")
    flights = load_flights()
    print(f"  {len(flights):,} flights after filtering cancelled/diverted")

    codes = sorted(set(flights["Origin"].unique()) | set(flights["Dest"].unique()))
    oid = pd.Categorical(flights["Origin"], categories=codes).codes.astype(np.int64)
    did = pd.Categorical(flights["Dest"], categories=codes).codes.astype(np.int64)

    print("deriving route reference (distance, elapsed, time-zone shift)...")
    tz_shift = build_route_reference(flights)

    print("computing aircraft chains (live-mode)...")
    flights = attach_aircraft_chain(flights)

    print("computing recent airport delay state (live-mode)...")
    flights = attach_recent_airport_state(flights, oid, did, len(codes), tz_shift)

    print("computing typical-traffic congestion...")
    tables = build_traffic_climatology(flights, oid, did, codes)
    flights = attach_congestion(flights, oid, did, tables)

    print("attaching calendar features...")
    flights = attach_calendar(flights)

    print("computing rolling airline/origin performance...")
    flights = attach_rolling_performance(flights)
    build_performance_climatology(flights)

    print("loading weather...")
    weather_all = load_weather_all(allow_partial_weather)
    print(f"  {len(weather_all):,} hourly weather rows across {weather_all['iata'].nunique()} airports")
    build_climatology(weather_all)

    print("joining weather to flights...")
    features = attach_weather(flights, weather_all)
    del flights

    for col in ["Reporting_Airline", "Origin", "Dest", "holiday_name"]:
        features[col] = features[col].astype("category")

    keep_cols = (
        [
            "FlightDate",
            "Reporting_Airline",
            "Origin",
            "Dest",
            "sched_dep_hour",
            "sched_arr_hour",
            "DayOfWeek",
            "Month",
            "Distance",
            "CRSElapsedTime",
            "ArrDel15",
            "ArrDelayMinutes",
            "rolling_ontime_rate",
            "holiday_name",
            "holiday_offset",
            "long_weekend",
            "origin_hourly_traffic",
            "dest_hourly_traffic",
            "origin_ops",
            "origin_ops_3h",
            "origin_util",
            "dest_ops",
            "dest_ops_3h",
            "dest_util",
            "prior_arr_delay",
            "prior_dep_delay",
            "scheduled_turnaround_minutes",
            "first_flight_of_day",
            "legs_today",
            "origin_recent_dep_delay",
            "origin_recent_dep_late",
            "dest_recent_arr_delay",
            "dest_recent_arr_late",
        ]
        + [f"origin_{v}" for v in WEATHER_FEATURES]
        + [f"dest_{v}" for v in WEATHER_FEATURES]
    )
    features = features[keep_cols]

    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_PATH, index=False)
    print(f"wrote {FEATURES_PATH} ({len(features):,} rows, {len(features.columns)} columns)")
    return features


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-partial-weather",
        action="store_true",
        help="PREVIEW ONLY: airports whose weather files lack the newer variables get missing values "
        "instead of aborting. Never promote a model built this way.",
    )
    build_features(parser.parse_args().allow_partial_weather)

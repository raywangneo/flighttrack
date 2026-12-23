"""Features that only exist once a flight is hours away ("live mode").

Two families, both built so a training row only uses information that would
genuinely be observable roughly one hour before scheduled departure:

  aircraft chain   what the *same airframe* did on its earlier legs today
                   (was it late arriving, how long is the planned turnaround,
                   how many legs deep is it). A future flight's aircraft is
                   unknowable days ahead, so these can't be in the main model.
  airport state    how late flights at the origin (departures) and destination
                   (arrivals) have been running over the last few hours — what
                   an FAA/ATC status feed or flight-tracking API would show.

None of this is wired into the backend: serving it needs a live data feed
(tail numbers, current delays) the project doesn't have yet. See
ml/src/train_live.py for the offline model that measures what it would be
worth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import RECENT_WINDOW_HOURS


def attach_aircraft_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Needs columns: Tail_Number, FlightDate, dep_min, arr_min, ArrDelayMinutes,
    DepDelayMinutes. Chains are per (Tail_Number, FlightDate) — they don't cross
    midnight, a deliberate simplification."""
    has_tail = df["Tail_Number"].notna() & (df["Tail_Number"] != "")
    chainable = df.loc[has_tail, ["Tail_Number", "FlightDate", "dep_min", "arr_min", "ArrDelayMinutes", "DepDelayMinutes"]]
    chainable = chainable.sort_values(["Tail_Number", "FlightDate", "dep_min"])

    grouped = chainable.groupby(["Tail_Number", "FlightDate"], observed=True)
    prior_arr_delay = grouped["ArrDelayMinutes"].shift(1)
    prior_dep_delay = grouped["DepDelayMinutes"].shift(1)
    prior_arr_min = grouped["arr_min"].shift(1)
    legs_today = grouped.cumcount() + 1
    turnaround = chainable["dep_min"] - prior_arr_min
    turnaround = turnaround.where(turnaround >= 0)  # negative => crossed local midnight, treat as unknown

    df["prior_arr_delay"] = prior_arr_delay.reindex(df.index).astype("float32")
    df["prior_dep_delay"] = prior_dep_delay.reindex(df.index).astype("float32")
    df["scheduled_turnaround_minutes"] = turnaround.reindex(df.index).astype("float32")
    df["legs_today"] = legs_today.reindex(df.index).fillna(1).astype("int16")

    # No earlier leg known (first flight of the day, or no tail number): the
    # delay inputs stay missing rather than being imputed — XGBoost routes
    # missing values natively, and a missing value is itself informative.
    df["first_flight_of_day"] = df["prior_arr_delay"].isna().astype("int8")
    return df


def _window_sums(grid_cumsum: np.ndarray, aid: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Sum of grid[aid, first..last] (inclusive) using a (A, H+1) cumulative sum;
    windows reaching before bucket 0 are clipped, entirely-before-start give 0."""
    n_buckets = grid_cumsum.shape[1] - 1
    hi = np.clip(last, -1, n_buckets - 1)
    lo = np.clip(first, 0, n_buckets)
    out = grid_cumsum[aid, hi + 1] - grid_cumsum[aid, lo]
    return np.where(hi >= lo, out, 0.0)


def _hour_grid(aid: np.ndarray, bucket: np.ndarray, values: np.ndarray, n_airports: int, n_buckets: int):
    """Per (airport, hourly bucket): sum of values, count, count of values >= 15,
    each as a cumulative sum along time. NaN values are ignored."""
    ok = ~np.isnan(values)
    flat = aid[ok].astype(np.int64) * n_buckets + bucket[ok]
    size = n_airports * n_buckets
    v = values[ok]
    total = np.bincount(flat, weights=v, minlength=size).reshape(n_airports, n_buckets)
    count = np.bincount(flat, minlength=size).reshape(n_airports, n_buckets).astype(np.float64)
    late = np.bincount(flat, weights=(v >= 15).astype(np.float64), minlength=size).reshape(n_airports, n_buckets)

    def cum(x):
        return np.concatenate([np.zeros((n_airports, 1)), np.cumsum(x, axis=1)], axis=1)

    return cum(total), cum(count), cum(late)


def attach_recent_airport_state(df: pd.DataFrame, oid: np.ndarray, did: np.ndarray, n_airports: int, tz_offset_min: np.ndarray) -> pd.DataFrame:
    """Recent delay state at the origin (departures) and destination (arrivals).

    Decision time = scheduled departure minus 60 minutes. For the origin the
    window is the RECENT_WINDOW_HOURS hourly buckets (by SCHEDULED hour,
    airport-local clock) ending just before the decision bucket; for the
    destination it's the same wall-clock moment expressed in destination-local
    time (via the route's time-zone shift). Each flight's own bucket is never
    inside its window. Using final delays of flights scheduled in those buckets
    is a mild approximation — a flight scheduled ~70 minutes ago that is still
    waiting at the gate would only show its delay-so-far in reality."""
    day_idx = (df["FlightDate"] - df["FlightDate"].min()).dt.days.to_numpy().astype(np.int64)
    n_buckets = (int(day_idx.max()) + 3) * 24  # padding for overnight arrivals
    dep_min = df["dep_min"].to_numpy().astype(np.int64)
    arr_min = df["arr_min"].to_numpy().astype(np.int64)

    # Hourly bucket each flight falls into at its own airport (scheduled time).
    dep_bucket = day_idx * 24 + dep_min // 60
    arr_bucket = day_idx * 24 + arr_min // 60 + np.where(arr_min < dep_min, 24, 0)

    dep_sum, dep_cnt, dep_late = _hour_grid(oid, dep_bucket, df["DepDelayMinutes"].to_numpy(dtype=np.float64), n_airports, n_buckets)
    arr_sum, arr_cnt, arr_late = _hour_grid(did, arr_bucket, df["ArrDelayMinutes"].to_numpy(dtype=np.float64), n_airports, n_buckets)

    w = RECENT_WINDOW_HOURS
    decision_o = (day_idx * 1440 + dep_min - 60) // 60
    decision_d = (day_idx * 1440 + dep_min + tz_offset_min.astype(np.int64) - 60) // 60

    def summarize(cs_sum, cs_cnt, cs_late, aid, decision):
        first, last = decision - w, decision - 1
        s = _window_sums(cs_sum, aid, first, last)
        c = _window_sums(cs_cnt, aid, first, last)
        l = _window_sums(cs_late, aid, first, last)
        enough = c >= 2
        mean = np.where(enough, s / np.maximum(c, 1), np.nan).astype("float32")
        share = np.where(enough, l / np.maximum(c, 1), np.nan).astype("float32")
        return mean, share

    df["origin_recent_dep_delay"], df["origin_recent_dep_late"] = summarize(dep_sum, dep_cnt, dep_late, oid, decision_o)
    df["dest_recent_arr_delay"], df["dest_recent_arr_late"] = summarize(arr_sum, arr_cnt, arr_late, did, decision_d)
    return df

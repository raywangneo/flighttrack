"""How much do the live features help N hours before departure?

train_live.py measures them at a single decision time and lets a row see the
inbound flight's final delay even if that plane has not landed yet. Here every
live input is rebuilt "as of" departure minus LEAD hours, using only what a
flight tracker could have shown at that moment:

  aircraft   the latest earlier leg of the same airframe that has LANDED, the
             departure delay of one still in the air, and how overdue one is
             that should have left but has not
  airports   delays at the origin (departures) and destination (arrivals) over
             the previous 3 clock hours, counting a still-waiting flight only
             for the delay it has built up so far

Still optimistic in one way: BTS records the airframe that actually flew, so the
test assumes the assignment was already known and never changed.

  python lead_time_check.py --check     # compare against a brute-force version
  python lead_time_check.py             # train and score (writes lead_time_results.csv)
  python lead_time_check.py --aircraft-only   # inbound plane without airport delays
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import train as T
from ablate_features import SEED, restrict_to_complete_weather, score
from build_features import load_flights
from common import MODELS_DIR, PROCESSED_DIR

LEADS_HOURS = [1, 3, 6, 12, 24]
TRAIN_SAMPLE = 3_000_000
VAL_SAMPLE = 400_000
TEST_SAMPLE = 1_000_000
N_TREES = 300
LEARNING_RATE = 0.12
MAX_LEGS_BACK = 24
WINDOW_HOURS = 3
REFERENCE_AIRPORT = "ATL"

CHAIN_COLS = [
    "legs_today",
    "scheduled_turnaround_minutes",
    "landed_arr_delay",
    "landed_minutes_before_dep",
    "landed_ground_slack",
    "airborne_dep_delay",
    "overdue_minutes",
    "legs_not_landed",
]
AIRPORT_COLS = [
    "origin_recent_dep_delay",
    "origin_recent_dep_late",
    "dest_recent_arr_delay",
    "dest_recent_arr_late",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def local_offsets(origin, dest, day, shift, n_airports, n_days, ref):
    """Minutes each airport's clock is ahead of the reference airport, per day.
    shift = destination clock minus origin clock, read off each flight's schedule;
    spread outwards from the reference airport."""
    off = np.full(n_airports * n_days, np.nan)
    off[ref * n_days : (ref + 1) * n_days] = 0.0
    okey = origin * n_days + day
    dkey = dest * n_days + day
    for _ in range(6):
        changed = 0
        for known, unknown, sign in ((okey, dkey, 1.0), (dkey, okey, -1.0)):
            m = ~np.isnan(off[known]) & np.isnan(off[unknown])
            if m.any():
                med = pd.Series(off[known[m]] + sign * shift[m]).groupby(unknown[m]).median()
                off[med.index.to_numpy()] = med.to_numpy()
                changed += len(med)
        if not changed:
            break
    table = off.reshape(n_airports, n_days)
    fill = pd.DataFrame(table).median(axis=1).fillna(0).to_numpy()
    return np.where(np.isnan(table), fill[:, None], table)


def prepare_flights():
    """Every flight on one common clock (the reference airport's local time)."""
    df = load_flights()[
        ["FlightDate", "Origin", "Dest", "Tail_Number", "dep_min", "arr_min",
         "CRSElapsedTime", "DepDelayMinutes", "ArrDelayMinutes"]
    ]
    codes = sorted(set(df["Origin"].unique()) | set(df["Dest"].unique()))
    o = pd.Categorical(df["Origin"], categories=codes).codes.astype(np.int64)
    d = pd.Categorical(df["Dest"], categories=codes).codes.astype(np.int64)
    day = (df["FlightDate"] - df["FlightDate"].min()).dt.days.to_numpy().astype(np.int64)
    dep_min = df["dep_min"].to_numpy().astype(np.int64)
    arr_min = df["arr_min"].to_numpy().astype(np.int64)
    elapsed = df["CRSElapsedTime"].fillna(df["CRSElapsedTime"].median()).to_numpy().astype(np.int64)

    raw = (arr_min - dep_min - elapsed) % 1440
    raw = np.where(raw > 720, raw - 1440, raw)
    shift = np.round(raw / 60) * 60
    offsets = local_offsets(o, d, day, shift, len(codes), int(day.max()) + 1, codes.index(REFERENCE_AIRPORT))

    # +3 days of padding keeps every time (and every look-back) positive
    dep = (day + 3) * 1440 + dep_min - offsets[o, day].astype(np.int64)
    arr = dep + elapsed
    implied = (arr + offsets[d, day].astype(np.int64)) % 1440
    log(f"clock check: {np.mean(implied == arr_min):.2%} of scheduled arrivals reproduced")

    dep_delay = np.nan_to_num(df["DepDelayMinutes"].to_numpy(dtype=np.float64))
    arr_delay = np.nan_to_num(df["ArrDelayMinutes"].to_numpy(dtype=np.float64))
    tail = df["Tail_Number"].fillna("").astype(str)
    tail_code = pd.factorize(tail)[0].astype(np.int64)
    tail_code[(tail == "").to_numpy()] = -1
    return {
        "o": o, "d": d, "day": day, "dep": dep, "arr": arr, "dep_delay": dep_delay,
        "arr_delay": arr_delay, "tail": tail_code, "n_airports": len(codes), "dep_min": dep_min,
        "FlightDate": df["FlightDate"].to_numpy(), "Origin": df["Origin"].to_numpy(),
        "arr_delay_raw": df["ArrDelayMinutes"].to_numpy(),
    }


def chain_features(f, targets, leads):
    """CHAIN_COLS for each lead time, for the flights at row numbers `targets`."""
    order = np.lexsort((f["dep"], f["tail"]))
    pos_of_row = np.empty(len(order), dtype=np.int64)
    pos_of_row[order] = np.arange(len(order))
    tail, dep, arr, day = (f[k][order] for k in ("tail", "dep", "arr", "day"))
    dep_delay, arr_delay = f["dep_delay"][order], f["arr_delay"][order]
    actual_dep = dep + dep_delay
    actual_arr = arr + arr_delay
    elapsed_cum = np.cumsum(arr - dep)

    pos = pos_of_row[targets]
    n = len(pos)
    my_dep, my_tail, my_day = dep[pos], tail[pos], day[pos]
    has_tail = my_tail >= 0

    legs_today = np.ones(n, dtype=np.float32)
    turnaround = np.full(n, np.nan, dtype=np.float32)
    out = {L: {c: np.full(n, np.nan, dtype=np.float32) for c in CHAIN_COLS} for L in leads}
    for L in leads:
        out[L]["legs_not_landed"] = np.zeros(n, dtype=np.float32)

    for k in range(1, MAX_LEGS_BACK + 1):
        idx = np.maximum(pos - k, 0)
        same = has_tail & (pos - k >= 0) & (tail[idx] == my_tail)
        if not same.any():
            break
        today = same & (day[idx] == my_day)
        legs_today += today
        if k == 1:
            gap = my_dep - arr[idx]
            turnaround = np.where(today & (gap >= 0), gap, np.nan).astype(np.float32)
        for L in leads:
            cols = out[L]
            now = my_dep - L * 60
            valid = same & (my_dep - dep[idx] <= (L + 24) * 60)
            landed = valid & (actual_arr[idx] <= now) & np.isnan(cols["landed_arr_delay"])
            cols["landed_arr_delay"][landed] = arr_delay[idx][landed]
            before = my_dep - arr[idx]
            cols["landed_minutes_before_dep"][landed] = before[landed]
            between = elapsed_cum[pos - 1] - elapsed_cum[idx]
            cols["landed_ground_slack"][landed] = (before - between)[landed]
            airborne = valid & (actual_dep[idx] <= now) & (actual_arr[idx] > now) & np.isnan(cols["airborne_dep_delay"])
            cols["airborne_dep_delay"][airborne] = dep_delay[idx][airborne]
            overdue = valid & (dep[idx] < now) & (actual_dep[idx] > now)
            # later k = earlier leg = longer overdue, so overwriting is right
            cols["overdue_minutes"][overdue] = (now - dep[idx])[overdue]
            cols["legs_not_landed"] += valid & (actual_arr[idx] > now)

    for L in leads:
        out[L]["legs_today"] = legs_today
        out[L]["scheduled_turnaround_minutes"] = turnaround
    return out


def airport_features(f, targets, leads):
    """AIRPORT_COLS for each lead time."""
    n_buckets = int(f["arr"].max()) // 60 + 2
    size = f["n_airports"] * n_buckets
    out = {L: {} for L in leads}
    for prefix, airport, when, delay in (
        ("origin_recent_dep", f["o"], f["dep"], f["dep_delay"]),
        ("dest_recent_arr", f["d"], f["arr"], f["arr_delay"]),
    ):
        bucket = when // 60
        flat = airport * n_buckets + bucket
        count = np.bincount(flat, minlength=size).astype(np.float32)
        acc = {L: [np.zeros(len(targets), dtype=np.float32) for _ in range(3)] for L in leads}
        for lag in range(1, WINDOW_HOURS + 1):
            # as seen at the start of the hour `lag` hours after the scheduled hour
            seen = np.minimum(delay, lag * 60 - (when - bucket * 60))
            total = np.bincount(flat, weights=seen, minlength=size).astype(np.float32)
            late = np.bincount(flat, weights=(seen >= 15).astype(np.float64), minlength=size).astype(np.float32)
            for L in leads:
                hour = (f["dep"][targets] - L * 60) // 60
                cell = airport[targets] * n_buckets + hour - lag
                acc[L][0] += total[cell]
                acc[L][1] += count[cell]
                acc[L][2] += late[cell]
        for L in leads:
            total, c, late = acc[L]
            enough = c >= 2
            out[L][f"{prefix}_delay"] = np.where(enough, total / np.maximum(c, 1), np.nan).astype(np.float32)
            out[L][f"{prefix}_late"] = np.where(enough, late / np.maximum(c, 1), np.nan).astype(np.float32)
    return out


def brute_force_check(n=150):
    """Recompute a few rows the slow, obvious way and compare."""
    f = prepare_flights()
    rng = np.random.default_rng(1)
    targets = rng.choice(len(f["dep"]), size=n, replace=False)
    leads = [1, 6, 24]
    chain = chain_features(f, targets, leads)
    airport = airport_features(f, targets, leads)
    bad = {}

    def same(a, b):
        return (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-3

    by_tail = pd.Series(np.arange(len(f["tail"]))).groupby(f["tail"]).indices
    for i, row in enumerate(targets):
        for L in leads:
            my_dep = f["dep"][row]
            now = my_dep - L * 60
            want = {c: np.nan for c in CHAIN_COLS + AIRPORT_COLS}
            legs = []
            if f["tail"][row] >= 0:
                legs = [j for j in by_tail[f["tail"][row]] if f["dep"][j] < my_dep and my_dep - f["dep"][j] <= (L + 24) * 60]
            legs.sort(key=lambda j: f["dep"][j])
            want["legs_not_landed"] = sum(f["arr"][j] + f["arr_delay"][j] > now for j in legs)
            for j in reversed(legs):
                if f["arr"][j] + f["arr_delay"][j] <= now and np.isnan(want["landed_arr_delay"]):
                    want["landed_arr_delay"] = f["arr_delay"][j]
                    want["landed_minutes_before_dep"] = my_dep - f["arr"][j]
                    between = sum(f["arr"][k] - f["dep"][k] for k in legs if f["dep"][k] > f["dep"][j])
                    want["landed_ground_slack"] = my_dep - f["arr"][j] - between
                if f["dep"][j] + f["dep_delay"][j] <= now < f["arr"][j] + f["arr_delay"][j] and np.isnan(want["airborne_dep_delay"]):
                    want["airborne_dep_delay"] = f["dep_delay"][j]
            for j in legs:
                if f["dep"][j] < now < f["dep"][j] + f["dep_delay"][j]:
                    want["overdue_minutes"] = now - f["dep"][j]
                    break
            hour = now // 60
            for prefix, key, when, delay in (
                ("origin_recent_dep", "o", f["dep"], f["dep_delay"]),
                ("dest_recent_arr", "d", f["arr"], f["arr_delay"]),
            ):
                m = (f[key] == f[key][row]) & (when // 60 >= hour - WINDOW_HOURS) & (when // 60 < hour)
                if m.sum() >= 2:
                    seen = np.minimum(delay[m], hour * 60 - when[m])
                    want[f"{prefix}_delay"] = seen.mean()
                    want[f"{prefix}_late"] = (seen >= 15).mean()
            for c in CHAIN_COLS:
                if c not in ("legs_today", "scheduled_turnaround_minutes") and not same(chain[L][c][i], want[c]):
                    bad[c] = bad.get(c, 0) + 1
            for c in AIRPORT_COLS:
                if not same(airport[L][c][i], want[c]):
                    bad[c] = bad.get(c, 0) + 1
    log(f"checked {n} flights x {len(leads)} lead times; mismatches: {bad or 'none'}")
    return 1 if bad else 0


def main(aircraft_only=False):
    # aircraft-only answers "is the inbound plane enough on its own?" for the
    # lead times that matter; the baseline is already in lead_time_results.csv
    leads = [1, 3, 6] if aircraft_only else LEADS_HOURS
    out_name = "lead_time_aircraft_only.csv" if aircraft_only else "lead_time_results.csv"
    cat, num = T.feature_lists(T.DEPLOYED_GROUPS)
    cols = sorted(set(["FlightDate", "ArrDelayMinutes"] + cat + num))
    log("loading features")
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet", columns=cols)
    df["row"] = np.arange(len(df), dtype=np.int64)
    df = restrict_to_complete_weather(df)
    for c in cat:
        df[c] = df[c].astype(str)
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])
    train, val, test = T.time_based_split(df)
    rng = np.random.default_rng(SEED)
    take = lambda fr, n: fr.sample(n=min(n, len(fr)), random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    train, val, test = take(train, TRAIN_SAMPLE), take(val, VAL_SAMPLE), take(test, TEST_SAMPLE)
    del df

    log("rebuilding flight times")
    f = prepare_flights()
    targets = np.concatenate([x["row"].to_numpy() for x in (train, val, test)])
    # rows must line up with features.parquet, or every live input would be wrong
    for part in (train, val, test):
        r = part["row"].to_numpy()
        assert (f["FlightDate"][r] == part["FlightDate"].to_numpy()).all()
        assert (f["Origin"][r] == part["Origin"].to_numpy()).all()
        assert np.allclose(f["arr_delay_raw"][r], part["ArrDelayMinutes"].to_numpy())
    log("building as-of features")
    chain = chain_features(f, targets, leads)
    airport = airport_features(f, targets, leads)
    del f
    bounds = np.cumsum([0, len(train), len(val), len(test)])

    priors = train[T.TARGET_COL].value_counts(normalize=True).reindex(range(len(T.BUCKET_LABELS))).fillna(0).to_numpy()
    maps = T.build_category_maps(pd.concat([x[cat] for x in (train, val, test)]), cat)
    results = []

    def run(name, lead, live_cols, coverage):
        log(f"training: {name}, lead={lead}")
        model, _ = T.fit_xgboost(train, val, maps, cat, num + live_cols, n_estimators=N_TREES, learning_rate=LEARNING_RATE)
        ll, base, auc = score(model, test, maps, cat, num + live_cols, priors)
        results.append({"variant": name, "lead_hours": lead, "log_loss": ll, "base_rate_log_loss": base,
                        "auc": auc, "inbound_info_share": coverage, "best_iter": model.best_iteration})
        pd.DataFrame(results).to_csv(MODELS_DIR / out_name, index=False)
        log(f"RESULT {name} lead={lead} log-loss={ll:.4f} (base {base:.4f}) AUC={auc:.4f} inbound={coverage}")

    if not aircraft_only:
        run("no live data", None, [], None)
    for L in leads:
        for c in CHAIN_COLS + AIRPORT_COLS:
            values = chain[L][c] if c in CHAIN_COLS else airport[L][c]
            for i, part in enumerate((train, val, test)):
                part[c] = values[bounds[i] : bounds[i + 1]]
        known = test[["landed_arr_delay", "airborne_dep_delay", "overdue_minutes"]].notna().any(axis=1).mean()
        if aircraft_only:
            run("aircraft only", L, CHAIN_COLS, round(float(known), 4))
        else:
            run("aircraft + airports", L, CHAIN_COLS + AIRPORT_COLS, round(float(known), 4))
            run("airports only", L, AIRPORT_COLS, None)

    log("done")
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(brute_force_check() if "--check" in sys.argv else main("--aircraft-only" in sys.argv))

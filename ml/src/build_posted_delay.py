"""How do flights that leave this late arrive? A lookup table for live mode.

The models never see the flight's own departure delay (it isn't known when they
are asked), so once an airline posts one the backend uses this table as a floor
on the risk: arrival-delay bucket shares by departure delay and scheduled flight
time (long flights can make more of it up).

The table treats a posted delay as if it were the delay that finally happens.
BTS only records the latter, so how often posted times move is NOT measured.

    python build_posted_delay.py     # writes ml/data/posted_delay.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import train as T
from build_features import load_flights
from common import ML_ROOT

POSTED_DELAY_PATH = ML_ROOT / "data" / "posted_delay.json"
DELAY_EDGES = [10, 15, 20, 30, 45, 60, 90, 120, 180]  # minutes; each bin runs to the next
ELAPSED_EDGES = [0, 90, 150, 240]  # scheduled minutes gate to gate


def main():
    df = load_flights()[["FlightDate", "CRSElapsedTime", "DepDelayMinutes", "ArrDelayMinutes"]].dropna()
    df[T.TARGET_COL] = T.derive_bucket(df["ArrDelayMinutes"])
    train, _, test = T.time_based_split(df)

    def bins(part):
        part = part[part["DepDelayMinutes"] >= DELAY_EDGES[0]]
        return part.assign(
            delay_bin=np.searchsorted(DELAY_EDGES, part["DepDelayMinutes"], side="right") - 1,
            elapsed_bin=np.searchsorted(ELAPSED_EDGES, part["CRSElapsedTime"], side="right") - 1,
        )

    k = len(T.BUCKET_LABELS)
    counts = bins(train).groupby(["delay_bin", "elapsed_bin", T.TARGET_COL]).size()
    table = [
        [
            [int(counts.get((i, j, b), 0)) for b in range(k)]
            for j in range(len(ELAPSED_EDGES))
        ]
        for i in range(len(DELAY_EDGES))
    ]
    smallest = min(sum(cell) for row in table for cell in row)
    probabilities = [[[round(n / sum(cell), 5) for n in cell] for cell in row] for row in table]
    with open(POSTED_DELAY_PATH, "w") as f:
        json.dump({"delay_edges": DELAY_EDGES, "elapsed_edges": ELAPSED_EDGES, "probabilities": probabilities}, f)
    print(f"wrote {POSTED_DELAY_PATH} (smallest cell: {smallest:,} flights)")

    # does it hold on months it was not built from?
    held = bins(test)
    p = np.array(probabilities)[held["delay_bin"], held["elapsed_bin"]]
    held = held.assign(said_late=1 - p[:, 0], was_late=(held[T.TARGET_COL] > 0).astype(float))
    by_bin = held.groupby("delay_bin")[["said_late", "was_late"]].mean()
    by_bin.index = [f"{DELAY_EDGES[i]}+ min" for i in by_bin.index]
    print("share arriving 15+ min late, held-out months:")
    print(by_bin.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())

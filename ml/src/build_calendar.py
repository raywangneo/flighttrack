"""Build ml/data/calendar_features.csv: one row per date with holiday features.

A lookup table rather than code run at serving time, so training and the
backend read identical values and there's no logic to keep in sync (the backend
ships a copy as backend/app/model/calendar_features.csv).

Features per date:
  holiday_name    nearest travel-relevant holiday period the date falls in
                  ("none" outside any), as a category
  holiday_offset  signed days from that holiday's anchor day (negative = before);
                  empty when holiday_name is "none"
  long_weekend    1 if the date is part of a Fri/Sat/Sun/Mon holiday weekend

Holiday dates are rule-based (Nth weekday of a month, Easter by the dateutil
algorithm) so the table can run well past the data we have. Events with no
rule (conventions, sports finals, spring-break peaks) are NOT covered.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter

from common import CALENDAR_PATH

FIRST_YEAR, LAST_YEAR = 2023, 2032


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th (1-based) given weekday (Mon=0) of the month."""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def holidays_for_year(year: int) -> list[tuple[str, date, int, int]]:
    """(name, anchor day, days_before, days_after) — how far each period reaches
    around its anchor. Wider windows where travel visibly spreads out."""
    thanksgiving = nth_weekday(year, 11, 3, 4)
    return [
        ("new_year", date(year, 1, 1), 2, 2),
        ("mlk_day", nth_weekday(year, 1, 0, 3), 3, 1),
        ("presidents_day", nth_weekday(year, 2, 0, 3), 3, 1),
        ("easter", easter(year), 3, 1),
        ("memorial_day", last_weekday(year, 5, 0), 3, 1),
        ("july_4th", date(year, 7, 4), 3, 3),
        ("labor_day", nth_weekday(year, 9, 0, 1), 3, 1),
        ("columbus_day", nth_weekday(year, 10, 0, 2), 3, 1),
        ("veterans_day", date(year, 11, 11), 1, 1),
        ("thanksgiving", thanksgiving, 5, 4),
        ("christmas", date(year, 12, 25), 6, 8),  # runs Dec 19 .. Jan 2
    ]


def build_calendar() -> pd.DataFrame:
    periods: list[tuple[str, date, int, int]] = []
    for y in range(FIRST_YEAR - 1, LAST_YEAR + 2):
        periods.extend(holidays_for_year(y))

    rows = []
    d = date(FIRST_YEAR, 1, 1)
    end = date(LAST_YEAR, 12, 31)
    while d <= end:
        best = None  # (abs offset, name, offset)
        for name, anchor, before, after in periods:
            off = (d - anchor).days
            if -before <= off <= after and (best is None or abs(off) < best[0]):
                best = (abs(off), name, off)
        if best is None:
            rows.append((d.isoformat(), "none", None, 0))
        else:
            rows.append((d.isoformat(), best[1], best[2], 0))
        d += timedelta(days=1)

    cal = pd.DataFrame(rows, columns=["date", "holiday_name", "holiday_offset", "long_weekend"])

    # Long weekend: a Mon or Fri holiday anchor makes the Sat+Sun next to it
    # (and the holiday itself) a long weekend. Anchors on other days (July 4th,
    # Christmas...) only count when they land on Fri/Mon.
    anchors = {a for _, a, _, _ in periods}
    flags = set()
    for a in anchors:
        if a.weekday() == 0:  # Monday: Fri before .. Mon
            flags.update(a - timedelta(days=k) for k in range(0, 4))
        elif a.weekday() == 4:  # Friday: Fri .. Mon after
            flags.update(a + timedelta(days=k) for k in range(0, 4))
    cal["long_weekend"] = cal["date"].map(lambda s: int(date.fromisoformat(s) in flags))

    CALENDAR_PATH.parent.mkdir(parents=True, exist_ok=True)
    cal.to_csv(CALENDAR_PATH, index=False)
    print(f"wrote {CALENDAR_PATH} ({len(cal)} dates, {(cal['holiday_name'] != 'none').mean():.0%} inside a holiday period)")
    return cal


if __name__ == "__main__":
    cal = build_calendar()
    sample = cal[cal["date"].isin(["2025-11-26", "2025-11-27", "2025-12-25", "2026-01-02", "2026-07-04", "2026-04-05", "2026-03-10"])]
    print(sample.to_string(index=False))

"""Live mode: what today's inbound airplane is doing, from FlightAware AeroAPI.

Costs money per lookup, so everything here is built around not spending by
accident: it is off without an API key, two lookups serve a flight for ten
minutes, and both a daily lookup cap and a monthly dollar budget stop it. Any
failure returns None and the prediction carries on without live data.

`chain_inputs` mirrors ml/src/lead_time_check.py's chain_features (what the
add-on model trained on); ml/tests/test_serving_parity.py checks the two agree.
Change both together.

Environment:
  FLIGHTAWARE_API_KEY           required; live mode is off without it
  FLIGHTAWARE_MONTHLY_BUDGET    dollars, default 4.50 (the free allowance is 5)
  FLIGHTAWARE_DAILY_LOOKUPS     default 60 (a prediction uses up to 2)
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests

log = logging.getLogger("uvicorn.error")

BASE_URL = "https://aeroapi.flightaware.com/aeroapi"
PRICE_PER_LOOKUP = 0.005
TIMEOUT_SECONDS = 8
CACHE_SECONDS = 600
USAGE_REFRESH_SECONDS = 600
MAX_LEAD_HOURS = 6.0
# A delayed flight is still worth looking up after its scheduled time has passed,
# and long delays are when live data matters most.
MIN_LEAD_HOURS = -12.0
# FlightAware may use a code BTS has since replaced (see ml/src/common.py).
AIRPORT_CODE_ALIASES = {"PBI": "DJT"}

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


@dataclass
class LiveResult:
    """`chain` is None when the airplane's day wasn't looked at (flight gone,
    no tail number, second lookup refused) but there may still be a departure
    delay or a note to pass on."""

    chain: dict[str, float] | None = None
    lead_hours: float = 0.0
    inbound: dict | None = None
    # expected, or once `departed` is True the actual, departure delay
    departure_delay: int | None = None
    departed: bool = False
    notes: list[str] = field(default_factory=list)


def _api_key() -> str:
    return os.environ.get("FLIGHTAWARE_API_KEY", "").strip()


def enabled() -> bool:
    return bool(_api_key())


def _reason(error: Exception) -> str:
    """What to log about a failed call: the status code if there was a reply."""
    response = getattr(error, "response", None)
    return f"HTTP {response.status_code}" if response is not None else type(error).__name__


class _Budget:
    """Month-to-date spend comes from FlightAware's own usage report (which
    survives restarts of this server), topped up with what this process has
    spent since. If the report can't be read, nothing is spent."""

    def __init__(self):
        self.lock = threading.Lock()
        self.month = self.day = None
        self.today = self.this_month = self.since_report = 0
        self.reported = 0.0
        self.checked_at = self.retry_at = 0.0

    def take(self, lookups: int) -> bool:
        """Reserve `lookups` calls, or refuse."""
        with self.lock:
            now = datetime.now(timezone.utc)
            if now.strftime("%Y-%m") != self.month:
                self.month, self.this_month, self.since_report = now.strftime("%Y-%m"), 0, 0
                self.reported, self.checked_at = 0.0, 0.0
            if now.date() != self.day:
                self.day, self.today = now.date(), 0
            if self.today + lookups > int(os.environ.get("FLIGHTAWARE_DAILY_LOOKUPS", "60")):
                return False
            if time.time() - self.checked_at > USAGE_REFRESH_SECONDS and not self._refresh(now):
                return False
            spent = max(self.reported + self.since_report * PRICE_PER_LOOKUP, self.this_month * PRICE_PER_LOOKUP)
            if spent + lookups * PRICE_PER_LOOKUP > float(os.environ.get("FLIGHTAWARE_MONTHLY_BUDGET", "4.50")):
                return False
            self.today += lookups
            self.this_month += lookups
            self.since_report += lookups
            return True

    def _refresh(self, now: datetime) -> bool:
        if time.time() < self.retry_at:
            return False
        try:
            usage = _request("/account/usage", {"start": now.strftime("%Y-%m-01")})
            self.reported = float(usage["total_cost"])
        except (requests.RequestException, KeyError, ValueError, TypeError) as e:
            log.warning("live: could not read AeroAPI usage (%s)", _reason(e))
            self.retry_at = time.time() + 60
            return False
        self.since_report, self.checked_at = 0, time.time()
        return True


_budget = _Budget()
_cache: dict[tuple, tuple[float, list]] = {}


def _request(path: str, params: dict) -> dict:
    resp = requests.get(BASE_URL + path, params=params, headers={"x-apikey": _api_key()}, timeout=TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()


def _flights(key: tuple, path: str, params: dict) -> list | None:
    """One paid lookup, cached. None = not allowed to spend or the call failed."""
    now = time.time()
    hit = _cache.get(key)
    if hit and hit[0] > now:
        return hit[1]
    if not _budget.take(1):
        return None
    try:
        result = _request(path, params).get("flights", [])
    except (requests.RequestException, ValueError) as e:
        log.warning("live: AeroAPI lookup failed (%s)", _reason(e))
        return None
    if len(_cache) > 500:
        _cache.clear()
    _cache[key] = (now + CACHE_SECONDS, result)
    return result


def _time(leg: dict, *names: str) -> datetime | None:
    for name in names:
        value = leg.get(name)
        if value:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return None


def _airport(leg: dict, end: str) -> str:
    code = (leg.get(end) or {}).get("code_iata") or ""
    return AIRPORT_CODE_ALIASES.get(code, code)


def _local_date(leg: dict):
    tz = (leg.get("origin") or {}).get("timezone") or "UTC"
    return _time(leg, "scheduled_out").astimezone(ZoneInfo(tz)).date()


def _minutes(delta: timedelta) -> float:
    return delta.total_seconds() / 60


def chain_inputs(ours: dict, legs: list[dict], now: datetime) -> tuple[dict[str, float], dict | None]:
    """The add-on model's inputs from the airplane's flight list, using only
    what has happened by `now`. Also returns the immediately previous leg."""
    my_out = _time(ours, "scheduled_out")
    lead = _minutes(my_out - now) / 60
    my_day = _local_date(ours)
    earlier = sorted(
        (
            leg for leg in legs
            if leg.get("fa_flight_id") != ours.get("fa_flight_id")
            and not (leg.get("cancelled") or leg.get("diverted") or leg.get("position_only"))
            and leg.get("type") != "General_Aviation"
            and leg.get("scheduled_out") and leg.get("scheduled_in")
            and _time(leg, "scheduled_out") < my_out
        ),
        key=lambda leg: _time(leg, "scheduled_out"),
    )

    out = {c: math.nan for c in CHAIN_COLS}
    out["legs_today"] = 1.0 + sum(_local_date(leg) == my_day for leg in earlier)
    previous = earlier[-1] if earlier else None
    if previous and _local_date(previous) == my_day:
        gap = _minutes(my_out - _time(previous, "scheduled_in"))
        if gap >= 0:
            out["scheduled_turnaround_minutes"] = gap

    window = [leg for leg in earlier if _minutes(my_out - _time(leg, "scheduled_out")) <= (lead + 24) * 60]
    pending = 0
    later_block = 0.0  # scheduled flying time of legs after the one being looked at
    later_departed = False
    for leg in reversed(window):
        sched_out, sched_in = _time(leg, "scheduled_out"), _time(leg, "scheduled_in")
        actual_out = _time(leg, "actual_out", "actual_off")
        actual_in = _time(leg, "actual_in", "actual_on")
        departed = actual_out is not None and actual_out <= now
        landed = actual_in is not None and actual_in <= now
        # no record at all although the airplane has flown since: a data gap
        unknown = actual_out is None and actual_in is None and later_departed
        if landed:
            if math.isnan(out["landed_arr_delay"]):
                out["landed_arr_delay"] = max(0.0, _minutes(actual_in - sched_in))
                before = _minutes(my_out - sched_in)
                out["landed_minutes_before_dep"] = before
                out["landed_ground_slack"] = before - later_block
        elif not unknown:
            pending += 1
            if departed:
                # wheels-off time would count taxiing as delay, so gate time only
                gate_out = _time(leg, "actual_out")
                if gate_out and math.isnan(out["airborne_dep_delay"]):
                    out["airborne_dep_delay"] = max(0.0, _minutes(gate_out - sched_out))
            elif sched_out < now:
                out["overdue_minutes"] = _minutes(now - sched_out)  # earliest leg wins
        later_departed = later_departed or departed
        later_block += _minutes(sched_in - sched_out)
    out["legs_not_landed"] = float(pending)
    return out, previous


def _describe_inbound(leg: dict, now: datetime) -> dict:
    sched_out, sched_in = _time(leg, "scheduled_out"), _time(leg, "scheduled_in")
    actual_out = _time(leg, "actual_out", "actual_off")
    actual_in = _time(leg, "actual_in", "actual_on")
    if actual_in and actual_in <= now:
        status, delay = "landed", _minutes(actual_in - sched_in)
    elif actual_out and actual_out <= now:
        expected = _time(leg, "estimated_in")
        status = "in_air"
        delay = _minutes(expected - sched_in) if expected else _minutes(actual_out - sched_out)
    else:
        expected = _time(leg, "estimated_out")
        status = "not_departed"
        delay = _minutes(expected - sched_out) if expected else None
    return {
        "flight": leg.get("ident_iata") or leg.get("ident"),
        "origin": _airport(leg, "origin"),
        "status": status,
        "delay_minutes": None if delay is None else round(delay),
    }


def lookup(airline: str, flight_number: str, origin: str, dest: str,
           departure_local: datetime, origin_timezone: str) -> LiveResult | None:
    """None when live data doesn't apply (too far out, no key, over budget,
    flight not found...)."""
    if not enabled() or not re.fullmatch(r"[A-Z0-9]{2}", airline) or not re.fullmatch(r"\d{1,4}", flight_number):
        return None
    now = datetime.now(timezone.utc)
    departure = departure_local.replace(tzinfo=ZoneInfo(origin_timezone))
    if not MIN_LEAD_HOURS <= _minutes(departure - now) / 60 <= MAX_LEAD_HOURS:
        return None

    ident = f"{airline}{flight_number}"
    flights = _flights(("flight", ident), f"/flights/{ident}", {"max_pages": 1})
    matches = []
    for f in flights or []:
        if _airport(f, "origin") != origin or _airport(f, "destination") != dest or not f.get("scheduled_out"):
            continue
        local = _time(f, "scheduled_out").astimezone(ZoneInfo(f["origin"].get("timezone") or origin_timezone))
        gap = abs(_minutes(local.replace(tzinfo=None) - departure_local))
        # schedule times in the app are rounded and drift with the season
        if local.date() == departure_local.date() and gap <= 90:
            matches.append((gap, f))
    if not matches:
        return None
    ours = min(matches, key=lambda m: m[0])[1]

    if ours.get("cancelled"):
        return LiveResult(notes=["FlightAware shows this flight as CANCELLED. Check with your airline."])
    if _time(ours, "actual_in", "actual_on"):
        return LiveResult(notes=["This flight has already landed. Below is the pre-departure estimate."])

    scheduled = _time(ours, "scheduled_out")
    expected = _time(ours, "estimated_out")
    if _time(ours, "actual_out", "actual_off"):
        # the gate time if recorded; wheels-off would count taxiing as delay
        left = _time(ours, "actual_out") or expected
        late = round(_minutes(left - scheduled)) if left else None
        return LiveResult(departure_delay=late, departed=True, notes=["This flight has already left the gate."])

    posted = round(_minutes(expected - scheduled)) if expected else None
    if now > scheduled:  # still here: at least this late, whatever is posted
        posted = max(posted or 0, round(_minutes(now - scheduled)))
    waiting = LiveResult(departure_delay=posted)
    registration = ours.get("registration")
    if not registration:
        return waiting

    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    legs = _flights(
        ("tail", registration, ours.get("fa_flight_id")),
        f"/flights/{quote(registration, safe='')}",
        {
            "ident_type": "registration",
            "start": stamp(scheduled - timedelta(hours=32)),
            "end": stamp(scheduled + timedelta(hours=1)),
            "max_pages": 1,
        },
    )
    if legs is None:
        return waiting
    chain, previous = chain_inputs(ours, legs, now)
    return LiveResult(
        chain=chain,
        lead_hours=_minutes(scheduled - now) / 60,
        inbound=_describe_inbound(previous, now) if previous else None,
        departure_delay=posted,
    )

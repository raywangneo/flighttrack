"""Shared constants for the FlightTrack ml pipeline."""

from pathlib import Path

ML_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ML_ROOT / "data" / "raw"
WEATHER_RAW_DIR = RAW_DIR / "weather"
PROCESSED_DIR = ML_ROOT / "data" / "processed"
MODELS_DIR = ML_ROOT / "models"
AIRPORTS_CSV = ML_ROOT / "data" / "airports.csv"
CLIMATOLOGY_PATH = ML_ROOT / "data" / "weather_climatology.parquet"
TRAFFIC_CLIMATOLOGY_PATH = ML_ROOT / "data" / "traffic_climatology.parquet"
PERFORMANCE_CLIMATOLOGY_PATH = ML_ROOT / "data" / "performance_climatology.parquet"
SCHEDULE_REFERENCE_PATH = ML_ROOT / "data" / "schedule_reference.parquet"
SCHEDULE_REFERENCE_MONTHS = 3
DEP_TIME_ROUNDING_MINUTES = 15

# Raw BTS column name for the airline that actually operated the flight
# (more predictive of delay patterns than the marketing/codeshare brand).
# Confirmed against a live download of the Marketing_Carrier export — this
# dataset has no "Reporting_Airline" column at all, unlike the legacy export.
AIRLINE_SOURCE_COL = "IATA_Code_Operating_Airline"

# Paired with AIRLINE_SOURCE_COL (the operating carrier) rather than the
# marketing-carrier flight number, so airline+flight_number stays internally
# consistent in codeshare cases (a marketing flight number can map to a
# different operating carrier's own numbering).
FLIGHT_NUMBER_COL = "Flight_Number_Operating_Airline"

BTS_COLUMNS = [
    "FlightDate",
    AIRLINE_SOURCE_COL,
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepDelayMinutes",
    "CRSArrTime",
    "ArrDelayMinutes",
    "ArrDel15",
    "Cancelled",
    "Diverted",
    "Distance",
    "DayOfWeek",
    "Month",
    "Year",
    "CRSElapsedTime",
    "Tail_Number",
    FLIGHT_NUMBER_COL,
]

# When an airport's IATA code changes, BTS simply switches to the new code from
# some month onward, which would split one physical airport into two in the
# model (old code: long history that stops; new code: a short history). Map old
# codes to the CURRENT code wherever flights are loaded so the airport keeps its
# full history. Add an entry whenever a code change shows up in new data
# (symptom: a busy airport's departures drop to 0 in one month while a
# never-before-seen code appears with similar volume).
AIRPORT_CODE_ALIASES = {
    "PBI": "DJT",  # Palm Beach Intl: BTS reports PBI through Jul 2026, DJT from Aug 2026
}

# Hourly variables confirmed available from Open-Meteo's historical archive API
# (what download_weather.py stores on disk). The archive has NO visibility, CAPE
# or winds-aloft fields (checked: they come back all-null); weather_code is the
# closest thing it offers for thunderstorms / fog / freezing precipitation.
WEATHER_HOURLY_VARS = [
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "cloud_cover_low",
    "temperature_2m",
    "dew_point_2m",
    "pressure_msl",
    "snow_depth",
    "wind_direction_10m",
    "weather_code",
]

# Per-airport weather features the model actually sees (see weather_features.py,
# which derives these from the raw hourly variables above). The first seven are
# raw values; the rest are derived. Each is used once for the origin and once
# for the destination, prefixed "origin_" / "dest_".
WEATHER_FEATURES = [
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "cloud_cover_low",
    "temperature_2m",
    "dewpoint_spread",  # temperature - dew point: small => fog / icing risk
    "pressure_msl",
    "snow_depth",
    "wind_dir_sin",
    "wind_dir_cos",
    "thunder",  # weather_code 95-99
    "fog",  # weather_code 45, 48
    "freezing_precip",  # weather_code 56, 57, 66, 67
]

CALENDAR_PATH = ML_ROOT / "data" / "calendar_features.csv"

# Per (origin, dest): typical distance, scheduled elapsed minutes and the
# time-zone shift between the two airports. The backend uses it to fill in the
# trip-specific inputs a /predict request doesn't carry (distance, elapsed time,
# local arrival hour) instead of falling back to dataset-wide medians.
ROUTE_REFERENCE_PATH = ML_ROOT / "data" / "route_reference.parquet"

# Congestion + live-mode feature names (computed in build_features.py).
CONGESTION_FEATURES = [
    "origin_hourly_traffic",
    "dest_hourly_traffic",
    "origin_ops",
    "origin_ops_3h",
    "origin_util",
    "dest_ops",
    "dest_ops_3h",
    "dest_util",
]
CALENDAR_FEATURES = ["holiday_name", "holiday_offset", "long_weekend"]

# Features that only exist once a flight is hours away (aircraft already flying,
# airport delay state right now). Trained into the offline "live" model only.
LIVE_FEATURES = [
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
RECENT_WINDOW_HOURS = 3  # airport-state window: the 3 hourly buckets ending 2 buckets before the flight

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

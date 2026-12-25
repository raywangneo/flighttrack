"""Copy the trained model artifacts from ml/models/ (and the derived
airports/climatology reference files) into backend/app/model/, where the
FastAPI backend loads them from. Run after train.py + build_features.py
have produced fresh artifacts.
"""

import shutil

from common import (
    AIRPORTS_CSV,
    CALENDAR_PATH,
    CLIMATOLOGY_PATH,
    ML_ROOT,
    MODELS_DIR,
    PERFORMANCE_CLIMATOLOGY_PATH,
    ROUTE_REFERENCE_PATH,
    SCHEDULE_REFERENCE_PATH,
    TRAFFIC_CLIMATOLOGY_PATH,
)

BACKEND_MODEL_DIR = ML_ROOT.parent / "backend" / "app" / "model"

FILES_TO_COPY = [
    (MODELS_DIR / "model.ubj", BACKEND_MODEL_DIR / "model.ubj"),
    (MODELS_DIR / "feature_metadata.json", BACKEND_MODEL_DIR / "feature_metadata.json"),
    (AIRPORTS_CSV, BACKEND_MODEL_DIR / "airports.csv"),
    (CLIMATOLOGY_PATH, BACKEND_MODEL_DIR / "weather_climatology.parquet"),
    (TRAFFIC_CLIMATOLOGY_PATH, BACKEND_MODEL_DIR / "traffic_climatology.parquet"),
    (PERFORMANCE_CLIMATOLOGY_PATH, BACKEND_MODEL_DIR / "performance_climatology.parquet"),
    (SCHEDULE_REFERENCE_PATH, BACKEND_MODEL_DIR / "schedule_reference.parquet"),
    (CALENDAR_PATH, BACKEND_MODEL_DIR / "calendar_features.csv"),
    (ROUTE_REFERENCE_PATH, BACKEND_MODEL_DIR / "route_reference.parquet"),
    # live-mode add-on: must be retrained whenever model.ubj is (the backend
    # checks and turns live mode off if the two don't match)
    (MODELS_DIR / "live" / "model_live.ubj", BACKEND_MODEL_DIR / "model_live.ubj"),
    (MODELS_DIR / "live" / "feature_metadata_live.json", BACKEND_MODEL_DIR / "feature_metadata_live.json"),
    # floor on the risk once a departure delay is posted (build_posted_delay.py)
    (ML_ROOT / "data" / "posted_delay.json", BACKEND_MODEL_DIR / "posted_delay.json"),
    (ML_ROOT / "data" / "airport_timezones.csv", BACKEND_MODEL_DIR / "airport_timezones.csv"),
]

if __name__ == "__main__":
    BACKEND_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for src, dst in FILES_TO_COPY:
        if not src.exists():
            raise FileNotFoundError(f"Missing expected artifact: {src}")
        shutil.copy2(src, dst)
        print(f"copied {src} -> {dst}")

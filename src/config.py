"""Central configuration: paths, seeds, split fractions and model settings.

Every number that affects the experiment lives here so the run can be
reproduced and documented in the report/poster.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Optional overrides (RAIN_DATA, RAIN_RESULTS) let tests point elsewhere;
# by default data/weatherAUS.csv and results/ are used.
DATA_PATH = Path(os.environ.get("RAIN_DATA", ROOT / "data" / "weatherAUS.csv"))
RESULTS_DIR = Path(os.environ.get("RAIN_RESULTS", ROOT / "results"))
FIG_DIR = RESULTS_DIR / "figures"

SEED = 42

# Chronological split (fractions of rows, ordered by date, no shuffling).
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15  # test = remaining 0.15

TARGET = "RainTomorrow"

# Columns that must never be used as inputs.
# RISK_MM = amount of rain tomorrow -> direct target leakage.
LEAKY_COLUMNS = ["RISK_MM"]

NUMERIC_FEATURES = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
]
# Heavily missing columns get an explicit "was missing" indicator.
MISSING_INDICATOR_FEATURES = ["Sunshine", "Evaporation", "Cloud9am", "Cloud3pm"]
WIND_DIR_FEATURES = ["WindGustDir", "WindDir9am", "WindDir3pm"]
BINARY_FEATURES = ["RainToday"]
CATEGORICAL_FEATURES = ["Location"]

# Stations highlighted in the per-location analysis (different climates).
FOCUS_LOCATIONS = ["Sydney", "Melbourne", "Brisbane", "Perth", "Darwin",
                   "Hobart", "Adelaide", "AliceSprings", "Cairns", "Canberra"]

# ANN training
EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 8

# Conventional ML: small grids tuned on the validation set only.
LR_C_GRID = [0.01, 0.1, 1.0, 10.0]
RF_N_ESTIMATORS = 200
RF_MIN_SAMPLES_LEAF_GRID = [1, 5, 20]

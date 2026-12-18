"""Loading, feature engineering, chronological splitting and preprocessing.

Leakage rules followed here:
  * RISK_MM (tomorrow's rainfall) is dropped.
  * The split is chronological: train = earliest dates, test = latest dates.
  * Every statistic (medians, scaling, one-hot categories) is fitted on the
    training split only and then applied unchanged to validation and test.

Timing: the forecast is issued at the end of day t, using only day-t
records (9am/3pm readings, Rainfall and Evaporation for the 24 h to 9am,
Sunshine and maximum gust of day t); nothing from day t+1 is used.
Note: in this dataset Rainfall is measured over the 24 h to 9am, so
RainTomorrow covers 9am of day t to 9am of day t+1. Afternoon inputs
(3pm readings, Sunshine, gust) therefore overlap the start of the target
period; see the README's limitations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS_DEG = {d: i * 22.5 for i, d in enumerate(COMPASS)}


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download weatherAUS.csv from "
            "https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package "
            "and place it in the data/ folder.")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise feature engineering (no statistics, so safe before the split)."""
    df = df.drop(columns=[c for c in C.LEAKY_COLUMNS if c in df.columns])
    df = df.dropna(subset=[C.TARGET]).copy()
    df[C.TARGET] = (df[C.TARGET] == "Yes").astype(int)
    df["RainToday"] = df["RainToday"].map({"Yes": 1.0, "No": 0.0})

    # Wind directions -> sine/cosine of the angle. Missing -> NaN here,
    # filled with 0 later (0,0 = "no direction") plus a missing flag.
    for col in C.WIND_DIR_FEATURES:
        rad = np.deg2rad(df[col].map(COMPASS_DEG))
        df[f"{col}_sin"] = np.sin(rad)
        df[f"{col}_cos"] = np.cos(rad)
        df[f"{col}_missing"] = df[col].isna().astype(float)

    month = df["Date"].dt.month
    df["Month"] = month
    df["Month_sin"] = np.sin(2 * np.pi * month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * month / 12)
    df["Season"] = month.map({12: "Summer", 1: "Summer", 2: "Summer",
                              3: "Autumn", 4: "Autumn", 5: "Autumn",
                              6: "Winter", 7: "Winter", 8: "Winter",
                              9: "Spring", 10: "Spring", 11: "Spring"})
    return df.sort_values(["Date", "Location"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame):
    """Split by date cut-offs so whole days fall into one partition."""
    dates = df["Date"].sort_values().to_numpy()
    n = len(dates)
    train_end = dates[int(n * C.TRAIN_FRAC)]
    val_end = dates[int(n * (C.TRAIN_FRAC + C.VAL_FRAC))]
    train = df[df["Date"] < train_end]
    val = df[(df["Date"] >= train_end) & (df["Date"] < val_end)]
    test = df[df["Date"] >= val_end]
    return train.copy(), val.copy(), test.copy()


def feature_columns(use_location: bool = True):
    wind_cyc = [f"{c}_{s}" for c in C.WIND_DIR_FEATURES for s in ("sin", "cos")]
    wind_miss = [f"{c}_missing" for c in C.WIND_DIR_FEATURES]
    cols = dict(
        numeric=C.NUMERIC_FEATURES,
        wind=wind_cyc,
        passthrough=wind_miss + ["Month_sin", "Month_cos"],
        binary=C.BINARY_FEATURES,
        categorical=C.CATEGORICAL_FEATURES if use_location else [],
    )
    return cols


def build_preprocessor(use_location: bool = True) -> ColumnTransformer:
    cols = feature_columns(use_location)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),  # training-set median
        ("scale", StandardScaler()),
    ])
    transformers = [
        ("num", numeric, cols["numeric"]),
        # 0/1 "was missing" flags for the heavily missing columns
        ("miss", MissingIndicator(features="all"), C.MISSING_INDICATOR_FEATURES),
        ("wind", SimpleImputer(strategy="constant", fill_value=0.0), cols["wind"]),
        ("pass", "passthrough", cols["passthrough"]),
        ("bin", SimpleImputer(strategy="most_frequent"), cols["binary"]),
    ]
    if cols["categorical"]:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             cols["categorical"]))
    return ColumnTransformer(transformers, verbose_feature_names_out=True)


def transform_split(pre: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    return pre.transform(df).astype(np.float32)


def prepare(use_location: bool = True, df: pd.DataFrame | None = None):
    """Return dict with X/y for train/val/test, the raw frames and the fitted
    preprocessor. Preprocessing is fitted on the training split only."""
    if df is None:
        df = engineer(load_raw())
    train, val, test = chronological_split(df)
    pre = build_preprocessor(use_location)
    pre.fit(train)
    out = {"pre": pre, "feature_names": list(pre.get_feature_names_out()),
           "frames": {"train": train, "val": val, "test": test}}
    for name, part in out["frames"].items():
        out[f"X_{name}"] = transform_split(pre, part)
        out[f"y_{name}"] = part[C.TARGET].to_numpy()
    return out


def class_weights(y: np.ndarray) -> dict[int, float]:
    """'Balanced' weights from the TRAINING labels: w_c = n / (2 * n_c).
    With ~22% rainy days this gives roughly w_0 = 0.64, w_1 = 2.3, so each
    class contributes equally to the loss."""
    n = len(y)
    n1 = int(y.sum())
    n0 = n - n1
    return {0: n / (2 * n0), 1: n / (2 * n1)}

"""
Housing ML Pipeline — preprocessing, training, serialization.
Run standalone to train and save the model:
    python housing_ml.py
"""

import re
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).parent / "Bengaluru_House_Data.csv"
MODEL_PATH = Path(__file__).parent / "housing_model.joblib"


def parse_sqft(val):
    try:
        return float(val)
    except (ValueError, TypeError):
        pass
    m = re.match(r"([\d.]+)\s*-\s*([\d.]+)", str(val))
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    return None


def parse_bhk(size_str):
    if pd.isna(size_str):
        return None
    m = re.match(r"(\d+)", str(size_str))
    return int(m.group(1)) if m else None


def normalize_area_type(at):
    at = re.sub(r"\s+", " ", str(at).strip().lower())
    mapping = {
        "super built-up area": "Super built-up Area",
        "built-up area": "Built-up Area",
        "plot area": "Plot Area",
        "carpet area": "Carpet Area",
    }
    return mapping.get(at, "Super built-up Area")


def _safe_transform(encoder, series):
    known = set(encoder.classes_)
    mapped = series.map(lambda x: x if x in known else encoder.classes_[0])
    return encoder.transform(mapped)


def load_and_clean(path=None):
    path = path or DATA_PATH
    df = pd.read_csv(path)
    df["bhk"] = df["size"].apply(parse_bhk)
    df["sqft"] = df["total_sqft"].apply(parse_sqft)
    df = df.dropna(subset=["price", "sqft", "bhk"])
    df["bath"] = df["bath"].fillna(df["bath"].median())
    df["balcony"] = df["balcony"].fillna(df["balcony"].median())
    df["location"] = df["location"].fillna("Other")
    df["area_type"] = df["area_type"].apply(normalize_area_type)
    df = df[(df["sqft"] >= 100) & (df["price"] > 0) &
            (df["bhk"] >= 1) & (df["bath"] >= 1)].copy()
    df["price_per_sqft"] = df["price"] * 1e5 / df["sqft"]

    # Index-based outlier removal (avoids pandas groupby column-drop bug)
    keep_mask = np.ones(len(df), dtype=bool)
    for _, grp_idx in df.groupby("location").groups.items():
        pps = df.loc[grp_idx, "price_per_sqft"]
        q1, q3 = pps.quantile(0.15), pps.quantile(0.85)
        bad = grp_idx[(pps < q1) | (pps > q3)]
        keep_mask[df.index.isin(bad)] = False
    df = df[keep_mask].copy()

    loc_counts = df["location"].value_counts()
    rare = loc_counts[loc_counts < 10].index
    df["location"] = df["location"].where(~df["location"].isin(rare), "Other")
    return df.reset_index(drop=True)


FEATURE_COLS = [
    "sqft", "bhk", "bath", "balcony",
    "loc_enc", "at_enc",
    "sqft_per_bhk", "bath_per_bhk", "log_sqft",
]


def build_features(df, loc_encoder=None, at_encoder=None, fit=True):
    fdf = df.copy()
    if fit:
        loc_encoder = LabelEncoder().fit(fdf["location"])
        at_encoder = LabelEncoder().fit(fdf["area_type"])
    fdf["loc_enc"] = _safe_transform(loc_encoder, fdf["location"])
    fdf["at_enc"] = _safe_transform(at_encoder, fdf["area_type"])
    fdf["sqft_per_bhk"] = fdf["sqft"] / fdf["bhk"].clip(1)
    fdf["bath_per_bhk"] = fdf["bath"] / fdf["bhk"].clip(1)
    fdf["log_sqft"] = np.log1p(fdf["sqft"])
    X = fdf[FEATURE_COLS].values
    y = fdf["price"].values if "price" in fdf.columns else None
    return X, y, loc_encoder, at_encoder


def train(df):
    X, y, loc_enc, at_enc = build_features(df, fit=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Ridge": Ridge(alpha=10),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            random_state=42, verbosity=0
        )
    if HAS_CAT:
        candidates["CatBoost"] = CatBoostRegressor(
            iterations=300, learning_rate=0.05, depth=6,
            random_state=42, verbose=False
        )

    results = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = float(r2_score(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        results[name] = {"model": model, "r2": r2, "rmse": rmse, "mae": mae}
        print(f"  {name}: R²={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}")

    best_name = max(results, key=lambda k: results[k]["r2"])
    best = results[best_name]
    print(f"\n✓ Best model: {best_name}  R²={best['r2']:.4f}")

    return {
        "model": best["model"],
        "model_name": best_name,
        "r2": best["r2"],
        "rmse": best["rmse"],
        "mae": best["mae"],
        "loc_encoder": loc_enc,
        "at_encoder": at_enc,
        "feature_cols": FEATURE_COLS,
        "all_results": {k: {m: v for m, v in v.items() if m != "model"} for k, v in results.items()},
        "train_size": len(X_train),
        "test_size": len(X_test),
        "locations": sorted(loc_enc.classes_.tolist()),
        "df": df,
    }


def predict_price(artifact, location, sqft, bhk, bath, balcony, area_type):
    loc_enc = artifact["loc_encoder"]
    at_enc = artifact["at_encoder"]
    norm_at = normalize_area_type(area_type)
    loc_clean = location.strip()
    if loc_clean not in set(loc_enc.classes_):
        loc_clean = "Other"
    if norm_at not in set(at_enc.classes_):
        norm_at = at_enc.classes_[0]
    loc_val = int(loc_enc.transform([loc_clean])[0])
    at_val = int(at_enc.transform([norm_at])[0])
    sqft_per_bhk = sqft / max(bhk, 1)
    bath_per_bhk = bath / max(bhk, 1)
    log_sqft = float(np.log1p(sqft))
    X = np.array([[sqft, bhk, bath, balcony, loc_val, at_val,
                   sqft_per_bhk, bath_per_bhk, log_sqft]])
    price = float(artifact["model"].predict(X)[0])
    price_per_sqft = (price * 1e5) / sqft if sqft > 0 else 0
    return {
        "predicted_price_lakhs": round(price, 2),
        "predicted_price_per_sqft": round(price_per_sqft, 2),
        "location_used": loc_clean,
        "area_type_used": norm_at,
    }


if __name__ == "__main__":
    print("Loading and cleaning data …")
    df = load_and_clean()
    print(f"Clean dataset: {len(df)} rows")
    print("\nTraining models …")
    artifact = train(df)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")

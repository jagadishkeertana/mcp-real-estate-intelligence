"""
Ghargyan (BBMP Guidance Value Schedule) — Data Pipeline
=========================================================
This dataset is an official BBMP property guidance-value rate schedule.
  rate_primary = guidance value per sqm (₹) for stamp duty / property tax.

Because rates are structurally assigned (not feature-predictable), the
"ML model" here is a Ward × PropertyType median lookup table, which is
honest and accurate for this domain.

Run standalone:  python ghargyan_ml.py
"""

import re
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).parent / "ghargyan_schedule.csv"
MODEL_PATH = Path(__file__).parent / "ghargyan_model.joblib"


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def parse_ward(pid_str) -> str:
    if pd.isna(pid_str):
        return "unknown"
    m = re.search(r"(\d{3})-[WIMOC]", str(pid_str))
    return m.group(1) if m else "unknown"


def classify_property_type(name: str) -> str:
    if pd.isna(name):
        return "Other"
    n = str(name).lower()
    if any(x in n for x in ["apartment", "apt", "flats", "flat"]):
        return "Apartment"
    if any(x in n for x in ["residency", "residence"]):
        return "Residency"
    if any(x in n for x in ["road", "main road", "cross road", "avenue"]):
        return "Road/Area"
    if any(x in n for x in ["layout", "nagar", "colony", "enclave", "extension"]):
        return "Layout/Colony"
    if any(x in n for x in ["villa", "bungalow", "house", "home"]):
        return "Villa/House"
    if any(x in n for x in ["commercial", "office", "shop"]):
        return "Commercial"
    return "Other"


def clean_property_name(text: str) -> str:
    if pd.isna(text):
        return ""
    t = str(text).replace("\\n", " ")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+\d{5,7}\s*$", "", t)  # strip trailing bare rate number
    return t.strip()


# ──────────────────────────────────────────────
# LOADING & CLEANING
# ──────────────────────────────────────────────

def load_and_clean(path=None) -> pd.DataFrame:
    path = path or DATA_PATH
    df = pd.read_csv(path, encoding="utf-8-sig")

    df["ward_no"] = df["pid_numbers"].apply(parse_ward)
    df["property_type"] = df["property_name_english"].apply(classify_property_type)
    df["clean_name"] = df["property_name_english"].apply(clean_property_name)

    # Forward-fill locality (sparse header rows in source PDF)
    df["locality"] = df["locality"].ffill()

    # Keep valid rate rows
    df = df[df["rate_primary"].notna()].copy()
    df = df[df["validation_status"].isin(["ok", "warning"])].copy()
    df = df[df["rate_primary"] >= 5000].copy()

    df["rate_secondary"] = df["rate_secondary"].fillna(df["rate_primary"])

    return df.reset_index(drop=True)


# ──────────────────────────────────────────────
# "MODEL" — Ward × Type median lookup table
# ──────────────────────────────────────────────

def build_lookup_model(df: pd.DataFrame) -> dict:
    """
    Build a median-rate lookup table: ward → property_type → stats.
    Falls back to overall median for unseen combinations.
    """
    lookup = {}

    # Ward × Type
    for (ward, ptype), grp in df.groupby(["ward_no", "property_type"]):
        lookup.setdefault(ward, {})[ptype] = {
            "median": float(grp["rate_primary"].median()),
            "mean": float(grp["rate_primary"].mean()),
            "min": float(grp["rate_primary"].min()),
            "max": float(grp["rate_primary"].max()),
            "count": int(len(grp)),
        }

    # Ward-level fallback
    ward_stats = {}
    for ward, grp in df.groupby("ward_no"):
        ward_stats[ward] = {
            "median": float(grp["rate_primary"].median()),
            "mean": float(grp["rate_primary"].mean()),
            "min": float(grp["rate_primary"].min()),
            "max": float(grp["rate_primary"].max()),
            "count": int(len(grp)),
        }

    # Overall fallback
    overall_median = float(df["rate_primary"].median())
    overall_mean = float(df["rate_primary"].mean())

    # Percentile tiers
    percentiles = {
        "p10": float(df["rate_primary"].quantile(0.10)),
        "p25": float(df["rate_primary"].quantile(0.25)),
        "p50": float(df["rate_primary"].quantile(0.50)),
        "p75": float(df["rate_primary"].quantile(0.75)),
        "p90": float(df["rate_primary"].quantile(0.90)),
    }

    # Compute "accuracy" as how well ward median predicts individual rates
    def ward_median_errors(row):
        w = row["ward_no"]
        return abs(row["rate_primary"] - ward_stats.get(w, {}).get("median", overall_median))
    df["_err"] = df.apply(ward_median_errors, axis=1)
    mae = float(df["_err"].mean())
    rmse = float(np.sqrt((df["_err"] ** 2).mean()))
    # R² vs naive overall median
    ss_res = float((df["_err"] ** 2).sum())
    ss_tot = float(((df["rate_primary"] - overall_median) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print(f"  Ward-median lookup: R²={r2:.4f}  RMSE=₹{rmse:,.0f}  MAE=₹{mae:,.0f}")
    print(f"  (Predicts any ward's property rate from its ward median)")

    return {
        "model_name": "Ward×Type Median Lookup",
        "lookup": lookup,
        "ward_stats": ward_stats,
        "overall_median": overall_median,
        "overall_mean": overall_mean,
        "percentiles": percentiles,
        "r2": round(r2, 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "train_size": len(df),
        "test_size": 0,
        "wards": sorted(ward_stats.keys()),
        "property_types": sorted(df["property_type"].unique().tolist()),
        "df": df,
    }


# ──────────────────────────────────────────────
# INFERENCE
# ──────────────────────────────────────────────

def predict_rate(artifact: dict, ward_no: str, property_type: str) -> dict:
    """Estimate guidance rate for a property using the lookup table."""
    lookup = artifact["lookup"]
    ward_stats = artifact["ward_stats"]

    ward_clean = str(ward_no).strip().zfill(3)

    # Resolve property type
    known_types = artifact["property_types"]
    ptype = property_type.strip()
    if ptype not in known_types:
        ptype = "Apartment"

    # Lookup: ward × type → ward → overall
    if ward_clean in lookup and ptype in lookup[ward_clean]:
        stats = lookup[ward_clean][ptype]
        source = f"ward {ward_clean} × {ptype}"
    elif ward_clean in ward_stats:
        stats = ward_stats[ward_clean]
        source = f"ward {ward_clean} (all types)"
    else:
        stats = {
            "median": artifact["overall_median"],
            "mean": artifact["overall_mean"],
            "min": artifact["percentiles"]["p10"],
            "max": artifact["percentiles"]["p90"],
            "count": artifact["train_size"],
        }
        source = "overall dataset median"

    return {
        "estimated_rate_per_sqm": round(stats["median"], 0),
        "rate_range_min": round(stats["min"], 0),
        "rate_range_max": round(stats["max"], 0),
        "based_on_n_properties": stats["count"],
        "estimation_source": source,
        "ward_used": ward_clean,
        "property_type_used": ptype,
    }


if __name__ == "__main__":
    print("Loading and cleaning Ghargyan schedule …")
    df = load_and_clean()
    print(f"Clean dataset: {len(df)} rows | {df['ward_no'].nunique()} wards")
    print("\nBuilding lookup model …")
    artifact = build_lookup_model(df)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")

import json
import math
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from mcp.server.fastmcp import FastMCP

from housing_ml import MODEL_PATH, load_and_clean, predict_price, train

# Initialize MCP server
mcp = FastMCP("Bengaluru Housing Intelligence")

# Load model or train automatically
if not MODEL_PATH.exists():
    print("[housing] Model not found. Training model...")
    df = load_and_clean()
    artifact = train(df)
    joblib.dump(artifact, MODEL_PATH)
    print("[housing] Model trained successfully.")

ARTIFACT = joblib.load(MODEL_PATH)
DF = ARTIFACT["df"]


def _json(obj):
    def convert(o):
        if isinstance(o, np.integer):
            return int(o)

        if isinstance(o, np.floating):
            return float(o)

        if isinstance(o, np.ndarray):
            return o.tolist()

        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None

        raise TypeError(f"Cannot serialize {type(o)}")

    return json.dumps(obj, indent=2, default=convert)


def locality_stats(location, bhk=None):
    sub = DF[DF["location"].str.lower() == location.lower()]

    if bhk is not None:
        sub_bhk = sub[sub["bhk"] == bhk]
    else:
        sub_bhk = sub

    if sub.empty:
        return {}

    stats = {
        "total_listings": int(len(sub)),
        "avg_price_lakhs": round(float(sub["price"].mean()), 2),
        "median_price_lakhs": round(float(sub["price"].median()), 2),
        "avg_price_per_sqft": round(float(sub["price_per_sqft"].mean()), 2),
        "avg_sqft": round(float(sub["sqft"].mean()), 2),
    }

    if bhk is not None and not sub_bhk.empty:
        stats["bhk_specific"] = {
            "bhk": bhk,
            "count": int(len(sub_bhk)),
            "avg_price_lakhs": round(float(sub_bhk["price"].mean()), 2),
        }

    return stats


@mcp.tool()
def predict_house_price(
    location: str,
    total_sqft: float,
    bhk: int,
    bath: float,
    balcony: float = 1,
    area_type: str = "Super built-up Area",
):
    """
    Predict Bengaluru house price.
    """
    try:
        result = predict_price(
            ARTIFACT,
            location=location,
            sqft=total_sqft,
            bhk=bhk,
            bath=bath,
            balcony=balcony,
            area_type=area_type,
        )

        stats = locality_stats(result["location_used"], bhk)

        if stats:
            avg_pps = stats.get("avg_price_per_sqft", 0)
            pred_pps = result["predicted_price_per_sqft"]

            if avg_pps > 0:
                delta = ((pred_pps - avg_pps) / avg_pps) * 100
            else:
                delta = 0

            result["locality_average_price_per_sqft"] = avg_pps
            result["difference_vs_locality_percent"] = round(delta, 2)

        result["model"] = ARTIFACT["model_name"]
        result["r2_score"] = round(ARTIFACT["r2"], 4)

        return _json(result)

    except Exception as e:
        return _json({"error": str(e)})


@mcp.tool()
def get_property_insights(location: str, bhk: Optional[int] = None):
    """
    Get locality housing insights.
    """
    try:
        stats = locality_stats(location, bhk)

        if not stats:
            return _json({"message": "Location not found"})

        return _json(stats)

    except Exception as e:
        return _json({"error": str(e)})


@mcp.tool()
def query_housing_data(
    location: Optional[str] = None,
    bhk: Optional[int] = None,
    min_sqft: Optional[float] = None,
    max_sqft: Optional[float] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
):
    """
    Query housing dataset.
    """
    try:
        sub = DF.copy()

        if location:
            sub = sub[sub["location"].str.lower().str.contains(location.lower(), na=False)]

        if bhk is not None:
            sub = sub[sub["bhk"] == bhk]

        if min_sqft is not None:
            sub = sub[sub["sqft"] >= min_sqft]

        if max_sqft is not None:
            sub = sub[sub["sqft"] <= max_sqft]

        if min_price is not None:
            sub = sub[sub["price"] >= min_price]

        if max_price is not None:
            sub = sub[sub["price"] <= max_price]

        if sub.empty:
            return _json({"message": "No matching properties found"})

        records = sub.head(10)[
            ["location", "bhk", "bath", "sqft", "price", "price_per_sqft"]
        ].to_dict(orient="records")

        return _json(records)

    except Exception as e:
        return _json({"error": str(e)})


@mcp.tool()
def model_metadata(dummy: Optional[str] = None):
    """
    Show ML model details.
    """
    try:
        return _json({
            "model_name": ARTIFACT["model_name"],
            "r2_score": ARTIFACT["r2"],
            "rmse": ARTIFACT["rmse"],
            "mae": ARTIFACT["mae"],
            "train_samples": ARTIFACT["train_size"],
            "test_samples": ARTIFACT["test_size"],
            "features": ARTIFACT["feature_cols"],
        })

    except Exception as e:
        return _json({"error": str(e)})


if __name__ == "__main__":
    mcp.run()
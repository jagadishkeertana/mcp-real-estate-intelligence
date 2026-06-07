import json
import math
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from mcp.server.fastmcp import FastMCP

from ghargyan_ml import (
    MODEL_PATH,
    load_and_clean,
    build_lookup_model,
    predict_rate,
)

mcp = FastMCP("Ghargyan BBMP Guidance Value Intelligence")

if not MODEL_PATH.exists():
    print("[ghargyan] Model not found — building now …")
    df = load_and_clean()
    artifact = build_lookup_model(df)
    joblib.dump(artifact, MODEL_PATH)
    print("[ghargyan] Model ready.")

ARTIFACT = joblib.load(MODEL_PATH)
DF = ARTIFACT["df"]

STAMP_DUTY_RATE = 0.05
REGISTRATION_RATE = 0.01
SURCHARGE_RATE = 0.02


def _json(obj):
    def _c(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        raise TypeError(f"Not serializable: {type(o)}")

    return json.dumps(obj, indent=2, default=_c)


def _search_df(
    name_query=None,
    pid_query=None,
    ward=None,
    property_type=None,
    min_rate=None,
    max_rate=None,
    locality=None,
):
    sub = DF.copy()

    if name_query:
        sub = sub[
            sub["clean_name"].str.lower().str.contains(
                str(name_query).lower(),
                na=False,
                regex=False
            )
        ]

    if pid_query:
        sub = sub[
            sub["pid_numbers"].str.lower().str.contains(
                str(pid_query).lower(),
                na=False,
                regex=False
            )
        ]

    if ward:
        w = str(ward).strip().zfill(3)
        sub = sub[sub["ward_no"] == w]

    if property_type:
        sub = sub[
            sub["property_type"].str.lower() == str(property_type).lower()
        ]

    if min_rate is not None and float(min_rate) > 0:
        sub = sub[sub["rate_primary"] >= float(min_rate)]

    if max_rate is not None and float(max_rate) > 0:
        sub = sub[sub["rate_primary"] <= float(max_rate)]

    if locality:
        sub = sub[
            sub["locality"].str.lower().str.contains(
                str(locality).lower(),
                na=False,
                regex=False
            )
        ]

    return sub


def _fmt_record(row):
    return {
        "serial_no": int(row["serial_no"]),
        "property_name": row["clean_name"],
        "locality": row.get("locality", ""),
        "ward_no": row["ward_no"],
        "property_type": row["property_type"],
        "pid_numbers": row.get("pid_numbers", ""),
        "rate_primary_per_sqm": float(row["rate_primary"]),
        "rate_secondary_per_sqm": (
            float(row["rate_secondary"])
            if pd.notna(row.get("rate_secondary"))
            else None
        ),
        "source_page": int(row["source_page"]),
        "validation_status": row["validation_status"],
    }


@mcp.tool()
def lookup_guidance_rate(
    property_name: Optional[str] = None,
    pid_number: Optional[str] = None,
    ward: Optional[str] = None,
    locality: Optional[str] = None,
    limit: int = 10,
):
    try:
        if not any([property_name, pid_number, ward, locality]):
            return _json({
                "status": "error",
                "message": "Provide at least one filter."
            })

        sub = _search_df(
            name_query=property_name,
            pid_query=pid_number,
            ward=ward,
            locality=locality,
        )

        records = [_fmt_record(r) for _, r in sub.head(limit).iterrows()]

        return _json({
            "status": "success",
            "total_found": len(sub),
            "showing": len(records),
            "properties": records,
        })

    except Exception as e:
        return _json({"status": "error", "message": str(e)})


@mcp.tool()
def estimate_stamp_duty(
    property_name: Optional[str] = None,
    pid_number: Optional[str] = None,
    ward: Optional[str] = None,
    area_sqm: Optional[float] = None,
    area_sqft: Optional[float] = None,
    manual_rate_per_sqm: Optional[float] = None,
):
    try:
        if (
            area_sqft is not None
            and area_sqft > 0
            and (area_sqm is None or area_sqm <= 0)
        ):
            area_sqm = area_sqft * 0.092903

        if area_sqm is None or area_sqm <= 0:
            return _json({
                "status": "error",
                "message": "Provide area_sqm or area_sqft."
            })

        if manual_rate_per_sqm is not None and manual_rate_per_sqm > 0:
            rate = manual_rate_per_sqm
            source_property = "Manual override"
        else:
            sub = _search_df(
                name_query=property_name,
                pid_query=pid_number,
                ward=ward
            )

            if not sub.empty:
                row = sub.iloc[0]
                rate = float(row["rate_primary"])
                source_property = row["clean_name"]
            elif ward:
                est = predict_rate(ARTIFACT, ward, "Apartment")
                rate = est["estimated_rate_per_sqm"]
                source_property = f"Ward {ward}"
            else:
                rate = ARTIFACT["overall_median"]
                source_property = "Dataset median"

        guidance_value = rate * area_sqm
        stamp_duty = guidance_value * STAMP_DUTY_RATE
        registration = guidance_value * REGISTRATION_RATE
        surcharge = guidance_value * SURCHARGE_RATE

        return _json({
            "status": "success",
            "property_identified": source_property,
            "guidance_value_inr": round(guidance_value),
            "stamp_duty": round(stamp_duty),
            "registration_fee": round(registration),
            "bbmp_surcharge": round(surcharge),
            "total": round(stamp_duty + registration + surcharge),
        })

    except Exception as e:
        return _json({"status": "error", "message": str(e)})


@mcp.tool()
def query_properties(
    property_name: Optional[str] = None,
    ward: Optional[str] = None,
    property_type: Optional[str] = None,
    locality: Optional[str] = None,
    min_rate: Optional[float] = None,
    max_rate: Optional[float] = None,
    limit: int = 15,
):
    try:
        sub = _search_df(
            name_query=property_name,
            ward=ward,
            property_type=property_type,
            locality=locality,
            min_rate=min_rate,
            max_rate=max_rate,
        )

        records = [_fmt_record(r) for _, r in sub.head(limit).iterrows()]

        return _json({
            "status": "success",
            "total_found": len(sub),
            "records": records,
        })

    except Exception as e:
        return _json({"status": "error", "message": str(e)})


@mcp.tool()
def ward_rate_analytics(ward: Optional[str] = None):
    try:
        if ward is not None and str(ward).strip():
            w = str(ward).strip().zfill(3)
            sub = DF[DF["ward_no"] == w]

            return _json({
                "status": "success",
                "ward": w,
                "count": len(sub),
                "median_rate": float(sub["rate_primary"].median()),
                "mean_rate": float(sub["rate_primary"].mean()),
                "min_rate": float(sub["rate_primary"].min()),
                "max_rate": float(sub["rate_primary"].max()),
            })

        return _json({
            "status": "success",
            "total_wards": int(DF["ward_no"].nunique()),
            "overall_median": ARTIFACT["overall_median"],
            "overall_mean": ARTIFACT["overall_mean"],
        })

    except Exception as e:
        return _json({"status": "error", "message": str(e)})


@mcp.tool()
def model_metadata():
    try:
        return _json({
            "model_name": ARTIFACT["model_name"],
            "r2": ARTIFACT["r2"],
            "rmse": ARTIFACT["rmse"],
            "mae": ARTIFACT["mae"],
            "rows": len(DF),
            "wards": int(DF["ward_no"].nunique()),
        })

    except Exception as e:
        return _json({"status": "error", "message": str(e)})


if __name__ == "__main__":
    mcp.run()
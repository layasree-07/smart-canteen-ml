"""Validation and joins for the Genpact Food Demand Forecasting tables.

The three source files contain weekly demand plus meal and centre metadata.
They do not contain preparation or waste quantities.
"""
from __future__ import annotations

from io import BytesIO
import pandas as pd


class GenpactValidationError(ValueError):
    """Raised when the three Genpact tables cannot be joined safely."""


TRAIN_REQUIRED = {"id", "week", "center_id", "meal_id", "checkout_price", "base_price",
                  "emailer_for_promotion", "homepage_featured", "num_orders"}
MEAL_REQUIRED = {"meal_id", "category", "cuisine"}
CENTER_REQUIRED = {"center_id", "city_code", "region_code", "center_type", "op_area"}


def _read(source):
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    elif isinstance(source, bytes):
        frame = pd.read_csv(BytesIO(source))
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        frame = pd.read_csv(source)
    else:
        frame = pd.read_csv(source)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    return frame


def merge_genpact_tables(train, meal_info, fulfilment_center_info):
    """Validate and join train.csv, meal_info.csv, and fulfilment_center_info.csv."""
    orders, meals, centres = map(_read, (train, meal_info, fulfilment_center_info))
    for name, frame, required in (("train.csv", orders, TRAIN_REQUIRED),
                                  ("meal_info.csv", meals, MEAL_REQUIRED),
                                  ("fulfilment_center_info.csv", centres, CENTER_REQUIRED)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise GenpactValidationError(f"{name} is missing columns: {', '.join(missing)}")
    if orders.empty:
        raise GenpactValidationError("train.csv has no demand records.")
    for name, frame, key in (("meal_info.csv", meals, "meal_id"),
                             ("fulfilment_center_info.csv", centres, "center_id")):
        if frame[key].isna().any():
            raise GenpactValidationError(f"{name} has missing {key} values.")
        if frame[key].duplicated().any():
            raise GenpactValidationError(f"{name} must have one row per {key}; duplicate keys found.")
    orders = orders.drop_duplicates().copy()
    for column in ["id", "week", "center_id", "meal_id", "checkout_price", "base_price",
                   "emailer_for_promotion", "homepage_featured", "num_orders"]:
        orders[column] = pd.to_numeric(orders[column], errors="coerce")
    invalid = orders[["id", "week", "center_id", "meal_id", "checkout_price", "base_price",
                      "emailer_for_promotion", "homepage_featured", "num_orders"]].isna().any(axis=1)
    invalid |= (orders[["id", "week", "center_id", "meal_id", "checkout_price", "base_price", "num_orders"]] < 0).any(axis=1)
    for column in ["id", "week", "center_id", "meal_id"]:
        invalid |= orders[column].mod(1).ne(0)
    if invalid.any():
        raise GenpactValidationError(f"train.csv contains {int(invalid.sum())} invalid demand row(s).")
    if orders.id.duplicated().any():
        raise GenpactValidationError("train.csv id values must be unique after exact duplicates are removed.")
    if not orders.emailer_for_promotion.isin([0, 1]).all() or not orders.homepage_featured.isin([0, 1]).all():
        raise GenpactValidationError("Promotion flags must contain only 0 or 1.")
    meals["meal_id"] = pd.to_numeric(meals.meal_id, errors="coerce")
    centres["center_id"] = pd.to_numeric(centres.center_id, errors="coerce")
    if meals.meal_id.isna().any() or centres.center_id.isna().any():
        raise GenpactValidationError("Metadata meal_id and center_id values must be numeric and non-missing.")
    merged = orders.merge(meals, on="meal_id", how="left", validate="many_to_one", indicator="meal_match")
    unmatched_meals = int((merged.meal_match == "left_only").sum())
    merged = merged.drop(columns="meal_match").merge(
        centres, on="center_id", how="left", validate="many_to_one", indicator="center_match")
    unmatched_centres = int((merged.center_match == "left_only").sum())
    if unmatched_meals or unmatched_centres:
        raise GenpactValidationError(
            f"Unmatched foreign keys: {unmatched_meals} meal_id row(s), "
            f"{unmatched_centres} center_id row(s). Check metadata tables."
        )
    for col in ["category", "cuisine", "center_type"]:
        merged[col] = merged[col].astype("string").str.strip()
    for col in ["city_code", "region_code", "op_area"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged["week"] = merged["week"].astype(int)
    merged["center_id"] = merged["center_id"].astype(int)
    merged["meal_id"] = merged["meal_id"].astype(int)
    merged["id"] = merged["id"].astype(int)
    return merged.sort_values(["week", "center_id", "meal_id"]).reset_index(drop=True)


def merge_uploaded_genpact(train_file, meal_file, centre_file):
    """Streamlit friendly bytes wrapper."""
    return merge_genpact_tables(train_file, meal_file, centre_file)

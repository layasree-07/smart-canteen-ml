"""Dataset loading, validation, and preparation."""
from __future__ import annotations

from io import BytesIO
import pandas as pd

REQUIRED_COLUMNS = ["date", "food_item", "day_of_week", "is_holiday", "temperature",
                    "special_event", "units_sold", "prepared_quantity", "waste_quantity"]
NUMERIC_COLUMNS = ["temperature", "units_sold", "prepared_quantity", "waste_quantity"]


class DatasetValidationError(ValueError):
    """Raised when a dataset cannot safely be used by the application."""


def load_dataset(source) -> pd.DataFrame:
    """Load a CSV path, bytes object, uploaded file, or DataFrame and validate it."""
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
    return preprocess_data(frame)


def preprocess_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers/types, remove exact duplicates, and reject unsafe rows."""
    df = frame.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise DatasetValidationError(f"Missing required columns: {', '.join(missing)}")
    df = df[REQUIRED_COLUMNS].drop_duplicates().copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["food_item"] = df["food_item"].astype("string").str.strip()
    df["day_of_week"] = df["day_of_week"].astype("string").str.strip()
    df["special_event"] = df["special_event"].fillna("None").astype("string").str.strip()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_holiday"] = df["is_holiday"].map(_to_bool)
    invalid = df["date"].isna() | df["food_item"].isna() | df["food_item"].eq("") \
        | df["day_of_week"].isna() | df["is_holiday"].isna()
    invalid |= df[NUMERIC_COLUMNS].isna().any(axis=1)
    invalid |= (df[NUMERIC_COLUMNS] < 0).any(axis=1)
    invalid |= df["waste_quantity"] > df["prepared_quantity"]
    invalid |= df["units_sold"] > df["prepared_quantity"]
    if invalid.any():
        raise DatasetValidationError(
            f"{int(invalid.sum())} row(s) have missing, invalid, or negative values; "
            "waste cannot exceed prepared quantity. Correct the CSV and upload again."
        )
    df["is_holiday"] = df["is_holiday"].astype(bool)
    # day_of_week is derived from date to prevent contradictory user-supplied values.
    df["day_of_week"] = df["date"].dt.day_name()
    df["units_sold"] = df["units_sold"].round().astype(int)
    df["prepared_quantity"] = df["prepared_quantity"].round().astype(int)
    df["waste_quantity"] = df["waste_quantity"].round().astype(int)
    return df.sort_values("date").reset_index(drop=True)


def _to_bool(value):
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "1", "y"}:
        return True
    if normalized in {"false", "no", "0", "n"}:
        return False
    return None


def dataset_diagnostics(frame: pd.DataFrame) -> dict:
    """Return display-friendly shape, type, missing-value, and duplicate diagnostics."""
    return {"rows": int(frame.shape[0]), "columns": int(frame.shape[1]),
            "shape": frame.shape, "dtypes": frame.dtypes.astype(str),
            "missing": frame.isna().sum(), "duplicate_rows": int(frame.duplicated().sum())}


def clean_canteen_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove exact duplicates and invalid/missing canteen rows, with explicit counts.

    No missing sales/targets are imputed. This is deliberate because fabricated
    demand labels would make downstream evaluation misleading.
    """
    df = frame.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise DatasetValidationError(f"Missing required columns: {', '.join(missing_columns)}")
    df = df[REQUIRED_COLUMNS]
    before = len(df)
    df = df.drop_duplicates().copy()
    duplicate_count = before - len(df)
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    df["food_item"] = df.food_item.astype("string").str.strip()
    df["special_event"] = df.special_event.fillna("None").astype("string").str.strip()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_holiday"] = df.is_holiday.map(_to_bool)
    invalid = df.date.isna() | df.food_item.isna() | df.food_item.eq("") | df.is_holiday.isna()
    invalid |= df[NUMERIC_COLUMNS].isna().any(axis=1)
    invalid |= (df[NUMERIC_COLUMNS] < 0).any(axis=1)
    invalid |= df.waste_quantity > df.prepared_quantity
    invalid |= df.units_sold > df.prepared_quantity
    removed_invalid = int(invalid.sum())
    cleaned = df.loc[~invalid].copy()
    if cleaned.empty:
        raise DatasetValidationError("No valid rows remain after cleaning.")
    cleaned["is_holiday"] = cleaned.is_holiday.astype(bool)
    cleaned["day_of_week"] = cleaned.date.dt.day_name()
    for col in ["units_sold", "prepared_quantity", "waste_quantity"]:
        cleaned[col] = cleaned[col].round().astype(int)
    cleaned = cleaned.sort_values("date").reset_index(drop=True)
    return cleaned, {"duplicates_removed": duplicate_count, "invalid_rows_removed": removed_invalid,
                     "rows_kept": len(cleaned)}

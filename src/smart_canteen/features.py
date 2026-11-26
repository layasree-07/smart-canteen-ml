"""Feature construction for demand models."""
import pandas as pd

FEATURE_COLUMNS = ["food_item", "day_of_week", "is_holiday", "temperature", "special_event",
                   "month", "day_of_year", "week_of_year"]
TARGET_COLUMN = "units_sold"


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    iso_week = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = iso_week
    return df


def prediction_row(food_item: str, date, temperature: float, is_holiday: bool,
                   special_event: str) -> pd.DataFrame:
    date = pd.Timestamp(date)
    row = pd.DataFrame([{"food_item": food_item, "day_of_week": date.day_name(),
                         "is_holiday": bool(is_holiday), "temperature": float(temperature),
                         "special_event": special_event or "None", "month": date.month,
                         "day_of_year": date.dayofyear,
                         "week_of_year": int(date.isocalendar().week)}])
    return row[FEATURE_COLUMNS]

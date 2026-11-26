"""Descriptive demand and actual waste calculations."""
import pandas as pd


def waste_summary(frame: pd.DataFrame) -> dict:
    prepared = int(frame.prepared_quantity.sum())
    sold = int(frame.units_sold.sum())
    wasted = int(frame.waste_quantity.sum())
    return {"prepared": prepared, "sold": sold, "wasted": wasted,
            "waste_percent": (100 * wasted / prepared) if prepared else 0.0}


def waste_by_item(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.groupby("food_item", as_index=False).agg(
        prepared=("prepared_quantity", "sum"), sold=("units_sold", "sum"),
        wasted=("waste_quantity", "sum"))
    result["waste_percent"] = (100 * result.wasted / result.prepared).fillna(0)
    return result.sort_values("wasted", ascending=False)


def potential_reduction(frame: pd.DataFrame) -> int:
    """Conservative opportunity: 20% of actual waste, rounded down."""
    return int(frame.waste_quantity.sum() * 0.20)

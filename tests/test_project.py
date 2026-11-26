from datetime import date, timedelta
import pandas as pd
import pytest
from smart_canteen.data import load_dataset, DatasetValidationError
from smart_canteen.features import engineer_features, prediction_row, FEATURE_COLUMNS
from smart_canteen.modeling import (train_and_compare, train_genpact_and_compare,
                                    genpact_prediction_row, predict_demand,
                                    save_model, load_model, load_model_metadata,
                                    model_feature_importance)
from smart_canteen.analytics import waste_summary, waste_by_item
from smart_canteen.sample_data import generate_sample
from smart_canteen.genpact import merge_genpact_tables, GenpactValidationError


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(generate_sample(tmp_path / "sample.csv", days=60))


def test_dataset_load_and_preprocess(dataset):
    assert len(dataset) == 300
    assert dataset.date.is_monotonic_increasing
    assert dataset.day_of_week.iloc[0] == dataset.date.iloc[0].day_name()


def test_validation_rejects_missing_column(dataset):
    with pytest.raises(DatasetValidationError, match="Missing required"):
        load_dataset(dataset.drop(columns="units_sold"))


def test_validation_rejects_invalid_values(dataset):
    broken = dataset.copy()
    broken.loc[0, "waste_quantity"] = broken.loc[0, "prepared_quantity"] + 1
    with pytest.raises(DatasetValidationError, match="invalid"):
        load_dataset(broken)


def test_feature_engineering_and_prediction_row(dataset):
    feats = engineer_features(dataset)
    assert set(FEATURE_COLUMNS).issubset(feats.columns)
    row = prediction_row("Masala Dosa", date(2026, 2, 1), 24, False, "None")
    assert row.iloc[0].day_of_week == "Sunday"
    assert list(row.columns) == FEATURE_COLUMNS


def test_training_predict_and_persist(dataset, tmp_path):
    metrics, predictions, model, name = train_and_compare(dataset)
    assert set(metrics.model) == {"Linear Regression", "Decision Tree", "Random Forest"}
    assert set(["MAE", "RMSE", "R2"]).issubset(metrics.columns)
    assert len(predictions) > 0 and name in set(metrics.model)
    row = prediction_row("Masala Dosa", date(2026, 2, 1), 24, False, "None")
    prediction = predict_demand(model, row)
    assert prediction >= 0
    path = save_model(model, tmp_path / "model.joblib", {"schema": "canteen", "model_name": name})
    assert predict_demand(load_model(path), row) == prediction
    assert load_model_metadata(path)["schema"] == "canteen"


def test_waste_calculations(dataset):
    summary = waste_summary(dataset)
    assert summary["prepared"] == int(dataset.prepared_quantity.sum())
    assert summary["sold"] == int(dataset.units_sold.sum())
    assert summary["wasted"] == int(dataset.waste_quantity.sum())
    assert 0 <= summary["waste_percent"] <= 100
    assert waste_by_item(dataset).wasted.sum() == summary["wasted"]


@pytest.fixture
def genpact_tables():
    centres = pd.DataFrame([
        {"center_id": c, "city_code": 10 + c, "region_code": 2, "center_type": "TYPE_A", "op_area": 3.5 + c}
        for c in (1, 2)
    ])
    meals = pd.DataFrame([
        {"meal_id": m, "category": "Rice" if m < 12 else "Snack", "cuisine": "Indian"}
        for m in (11, 12, 13)
    ])
    rows = []
    row_id = 1
    for week in range(1, 21):
        for center in (1, 2):
            for meal in (11, 12, 13):
                rows.append({"id": row_id, "week": week, "center_id": center, "meal_id": meal,
                             "checkout_price": 100 + meal + week % 3,
                             "base_price": 110 + meal, "emailer_for_promotion": int(week % 4 == 0),
                             "homepage_featured": int(week % 5 == 0),
                             "num_orders": 20 + week * 2 + center * 3 + meal % 10})
                row_id += 1
    return pd.DataFrame(rows), meals, centres


def test_genpact_merge_uses_expected_keys_and_has_no_waste(genpact_tables):
    train, meals, centres = genpact_tables
    merged = merge_genpact_tables(train, meals, centres)
    assert len(merged) == len(train)
    assert {"category", "cuisine", "center_type", "op_area"}.issubset(merged.columns)
    assert not {"prepared_quantity", "waste_quantity"}.intersection(merged.columns)


def test_genpact_validation_rejects_duplicate_metadata_and_unmatched_key(genpact_tables):
    train, meals, centres = genpact_tables
    with pytest.raises(GenpactValidationError, match="duplicate keys"):
        merge_genpact_tables(train, pd.concat([meals, meals.iloc[[0]]]), centres)
    bad = train.copy()
    bad.loc[0, "meal_id"] = 999
    with pytest.raises(GenpactValidationError, match="Unmatched foreign keys"):
        merge_genpact_tables(bad, meals, centres)


def test_genpact_model_eval_prediction_and_tree_importance(genpact_tables):
    train, meals, centres = genpact_tables
    merged = merge_genpact_tables(train, meals, centres)
    metrics, predictions, model, name = train_genpact_and_compare(merged)
    assert set(metrics.model) == {"Linear Regression", "Decision Tree", "Random Forest"}
    assert set(["MAE", "RMSE", "R2"]).issubset(metrics.columns)
    assert predictions.week.min() > merged.week.min()
    row = genpact_prediction_row(merged, 21, 1, 11, 120.0, 130.0, False, True)
    assert predict_demand(model, row) >= 0
    if name != "Linear Regression":
        assert model_feature_importance(model) is not None


def test_canteen_cleaning_reports_duplicates_and_invalid_rows(dataset):
    from smart_canteen.data import clean_canteen_data
    valid = dataset.iloc[[0]].copy()
    invalid = valid.copy()
    invalid["units_sold"] = invalid["units_sold"].astype(float)
    invalid.loc[:, "units_sold"] = float("nan")
    raw = pd.concat([valid, valid, invalid], ignore_index=True)
    cleaned, report = clean_canteen_data(raw)
    assert len(cleaned) == 1
    assert report == {"duplicates_removed": 1, "invalid_rows_removed": 1, "rows_kept": 1}

from datetime import date, timedelta
import pandas as pd
import pytest
from smart_canteen.data import load_dataset, DatasetValidationError
from smart_canteen.features import engineer_features, prediction_row, FEATURE_COLUMNS
from smart_canteen.modeling import train_and_compare, predict_demand, save_model, load_model
from smart_canteen.analytics import waste_summary, waste_by_item
from smart_canteen.sample_data import generate_sample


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
    assert set(["MAE", "RMSE", "R²"]).issubset(metrics.columns)
    assert len(predictions) > 0 and name in set(metrics.model)
    row = prediction_row("Masala Dosa", date(2026, 2, 1), 24, False, "None")
    prediction = predict_demand(model, row)
    assert prediction >= 0
    path = save_model(model, tmp_path / "model.joblib")
    assert predict_demand(load_model(path), row) == prediction


def test_waste_calculations(dataset):
    summary = waste_summary(dataset)
    assert summary["prepared"] == int(dataset.prepared_quantity.sum())
    assert summary["sold"] == int(dataset.units_sold.sum())
    assert summary["wasted"] == int(dataset.waste_quantity.sum())
    assert 0 <= summary["waste_percent"] <= 100
    assert waste_by_item(dataset).wasted.sum() == summary["wasted"]

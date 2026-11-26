"""Leakage-aware model training, evaluation, persistence, and inference."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from .features import FEATURE_COLUMNS, TARGET_COLUMN, engineer_features

CATEGORICAL = ["food_item", "day_of_week", "special_event"]
NUMERIC = ["is_holiday", "temperature", "month", "day_of_year", "week_of_year"]


def chronological_split(frame: pd.DataFrame, test_fraction: float = 0.2):
    """Split by unique date, keeping all rows from one date together."""
    df = engineer_features(frame).sort_values("date").reset_index(drop=True)
    dates = np.array(sorted(df["date"].unique()))
    if len(dates) < 2:
        raise ValueError("At least two distinct dates are required for a time-based split.")
    cut = max(1, min(len(dates) - 1, int(np.floor(len(dates) * (1 - test_fraction)))))
    boundary = dates[cut]
    return df[df.date < boundary].copy(), df[df.date >= boundary].copy()


def _pipeline(model):
    prep = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), NUMERIC),
    ])
    return Pipeline([("preprocess", prep), ("model", model)])


def train_and_compare(frame: pd.DataFrame):
    train, test = chronological_split(frame)
    if len(train) < 5 or len(test) < 2:
        raise ValueError("Need at least 5 training rows and 2 later test rows; add more history.")
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=2, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2,
                                                  random_state=42, n_jobs=-1),
    }
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET_COLUMN]
    results, fitted = [], {}
    for name, estimator in models.items():
        pipe = _pipeline(estimator)
        pipe.fit(X_train, y_train)
        pred = np.maximum(0, pipe.predict(X_test))
        results.append({"model": name,
                        "MAE": mean_absolute_error(y_test, pred),
                        "RMSE": mean_squared_error(y_test, pred) ** 0.5,
                        "R2": r2_score(y_test, pred) if len(y_test) >= 2 else float("nan")})
        fitted[name] = pipe
    metrics = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    best_name = metrics.iloc[0]["model"]
    predictions = test[["date", "food_item", TARGET_COLUMN]].copy()
    predictions["predicted_demand"] = np.maximum(0, fitted[best_name].predict(X_test)).round().astype(int)
    return metrics, predictions, fitted[best_name], best_name


def save_model(model, path, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    if metadata is not None:
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_model(path):
    return joblib.load(path)


def load_model_metadata(path):
    metadata_path = Path(path).with_suffix(".json")
    if not metadata_path.exists():
        return None
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def predict_demand(model, features: pd.DataFrame) -> int:
    required = (GENPACT_FEATURE_COLUMNS if set(GENPACT_FEATURE_COLUMNS).issubset(features.columns)
                else FEATURE_COLUMNS)
    if not set(required).issubset(features.columns):
        raise ValueError("Prediction features are incomplete.")
    return max(0, int(round(float(model.predict(features[required])[0]))))


GENPACT_FEATURE_COLUMNS = ["week", "center_id", "meal_id", "checkout_price", "base_price",
                           "emailer_for_promotion", "homepage_featured", "category", "cuisine",
                           "city_code", "region_code", "center_type", "op_area"]
GENPACT_CATEGORICAL = ["center_id", "meal_id", "category", "cuisine", "city_code",
                       "region_code", "center_type"]
GENPACT_NUMERIC = [c for c in GENPACT_FEATURE_COLUMNS if c not in GENPACT_CATEGORICAL]


def _genpact_pipeline(model):
    transformer = ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore"))]), GENPACT_CATEGORICAL),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), GENPACT_NUMERIC),
    ])
    return Pipeline([("preprocess", transformer), ("model", model)])


def train_genpact_and_compare(frame: pd.DataFrame):
    """Train on earlier weeks and evaluate on later weeks without using target in features."""
    df = frame.sort_values("week").reset_index(drop=True)
    weeks = np.array(sorted(df.week.unique()))
    if len(weeks) < 2:
        raise ValueError("At least two distinct weeks are required for a time-based split.")
    cut = max(1, min(len(weeks) - 1, int(np.floor(len(weeks) * 0.8))))
    boundary = weeks[cut]
    train, test = df[df.week < boundary], df[df.week >= boundary]
    if len(train) < 5 or len(test) < 2:
        raise ValueError("Need at least 5 earlier-week rows and 2 later-week rows to evaluate.")
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=2, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2,
                                               random_state=42, n_jobs=-1),
    }
    X_train, X_test = train[GENPACT_FEATURE_COLUMNS], test[GENPACT_FEATURE_COLUMNS]
    y_train, y_test = train["num_orders"], test["num_orders"]
    results, fitted = [], {}
    for name, estimator in estimators.items():
        pipe = _genpact_pipeline(estimator)
        pipe.fit(X_train, y_train)
        pred = np.maximum(0, pipe.predict(X_test))
        results.append({"model": name, "MAE": mean_absolute_error(y_test, pred),
                        "RMSE": mean_squared_error(y_test, pred) ** 0.5,
                        "R2": r2_score(y_test, pred)})
        fitted[name] = pipe
    metrics = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    best_name = str(metrics.iloc[0]["model"])
    predictions = test[["week", "center_id", "meal_id", "num_orders"]].copy()
    predictions["predicted_demand"] = np.maximum(
        0, fitted[best_name].predict(X_test)).round().astype(int)
    predictions["residual"] = predictions.num_orders - predictions.predicted_demand
    return metrics, predictions, fitted[best_name], best_name


def genpact_prediction_row(frame: pd.DataFrame, week: int, center_id: int, meal_id: int,
                            checkout_price: float, base_price: float,
                            emailer_for_promotion: bool, homepage_featured: bool) -> pd.DataFrame:
    """Build an inference row from selected meal and center metadata plus future-known fields."""
    meal = frame.loc[frame.meal_id == meal_id].iloc[0]
    center = frame.loc[frame.center_id == center_id].iloc[0]
    row = {"week": int(week), "center_id": int(center_id), "meal_id": int(meal_id),
           "checkout_price": float(checkout_price), "base_price": float(base_price),
           "emailer_for_promotion": int(bool(emailer_for_promotion)),
           "homepage_featured": int(bool(homepage_featured)), "category": meal.category,
           "cuisine": meal.cuisine, "city_code": center.city_code,
           "region_code": center.region_code, "center_type": center.center_type,
           "op_area": center.op_area}
    return pd.DataFrame([row], columns=GENPACT_FEATURE_COLUMNS)


def model_feature_importance(model):
    """Return tree feature importance only when the fitted estimator supports it."""
    estimator = model.named_steps.get("model")
    if not hasattr(estimator, "feature_importances_"):
        return None
    names = model.named_steps["preprocess"].get_feature_names_out()
    return pd.DataFrame({"feature": names, "importance": estimator.feature_importances_}).sort_values(
        "importance", ascending=False).reset_index(drop=True)


def prediction_explanation(model, features: pd.DataFrame, importance=None):
    """State prediction inputs and, for tree models, the strongest global model features."""
    details = ", ".join(f"{col}={features.iloc[0][col]}" for col in features.columns)
    if importance is not None and not importance.empty:
        top = importance.iloc[0].feature
        return f"Estimated from {details}. This tree model's strongest global split signal is {top}; it is not a causal explanation."
    return f"Estimated from {details}. This Linear Regression model does not expose tree feature importance."

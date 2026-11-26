"""Leakage-aware model training, evaluation, persistence, and inference."""
from pathlib import Path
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
                        "R²": r2_score(y_test, pred) if len(y_test) >= 2 else float("nan")})
        fitted[name] = pipe
    metrics = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    best_name = metrics.iloc[0]["model"]
    predictions = test[["date", "food_item", TARGET_COLUMN]].copy()
    predictions["predicted_demand"] = np.maximum(0, fitted[best_name].predict(X_test)).round().astype(int)
    return metrics, predictions, fitted[best_name], best_name


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path):
    return joblib.load(path)


def predict_demand(model, features: pd.DataFrame) -> int:
    if not set(FEATURE_COLUMNS).issubset(features.columns):
        raise ValueError("Prediction features are incomplete.")
    return max(0, int(round(float(model.predict(features[FEATURE_COLUMNS])[0]))))

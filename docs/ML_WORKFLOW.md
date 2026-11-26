# Machine Learning Workflow

## 1. Select a data path

The app has two demand schemas. Canteen records have a calendar date and can also carry preparation and waste columns. Genpact records use weekly order counts joined to meal and centre lookup tables. Waste analysis always consumes a separate canteen dataset, never Genpact orders.

## 2. Inspect and validate

The dataset page reports row/column count, dtypes, missing values, and duplicate rows. Canteen cleaning removes exact duplicates and rows with invalid/missing fields and reports counts. It does not impute a missing sales target. Genpact validation checks required schemas, binary promotion flags, numeric fields, unique metadata keys, and foreign-key coverage.

## 3. Join Genpact metadata

`train.csv.meal_id` joins to `meal_info.csv.meal_id`; `train.csv.center_id` joins to `fulfilment_center_info.csv.center_id`. Both joins use left joins with `many_to_one` validation, preserving order rows and rejecting duplicate metadata keys or unmatched keys. The output describes weekly demand and contains no preparation/waste totals.

## 4. Build inference-ready features

For canteen records, the target is `units_sold`. Food item, weekday, holiday, temperature, event, month, day of year, and ISO week are known at planning time. `prepared_quantity`, `waste_quantity`, and target sales do not enter the feature matrix.

For Genpact, the target is `num_orders`. The model uses week, centre and meal IDs, checkout/base prices, promotion flags, and joined metadata. Future inference accepts a future week, centre, meal, price, and promotion flags. It never asks for future order count.

## 5. Split by time

Rows sort by unique date or source week. The first 80% of unique times train; the latest 20% are held out. Rows for the same time period stay together. At least two time points, five training rows, and two holdout rows are required.

## 6. Fit preprocessing and candidates

Categorical columns use most-frequent imputation and one-hot encoding with unseen values ignored. Numeric columns use median imputation and standard scaling. These transformers are pipeline steps and are fit only on training rows. Candidates are Linear Regression, a constrained Decision Tree, and Random Forest.

## 7. Evaluate and select

The holdout produces mean absolute error, root mean squared error, and R-squared. The lowest-MAE candidate is selected. The dashboard displays every candidate's metrics, actual-versus-predicted values, residuals, and prediction downloads. A single holdout is not a confidence interval and may not represent future seasons.

For trees, impurity-based feature importance is extracted with transformed pipeline feature names. Linear Regression has no tree feature-importance chart; the app does not claim one. Importance is descriptive and not causal.

## 8. Save and predict

The fitted pipeline is saved using Joblib alongside JSON metadata identifying its dataset schema and selected algorithm. Inference inputs are constructed in training feature order. Predictions are clamped at zero and rounded to whole orders/portions. The 5% planning buffer is a visible convention and is not an estimated waste quantity. Prediction history is kept in the current session and can be downloaded.

## 9. Analyze waste separately

Prepared/sold/wasted totals, rates, item summaries, and trends use only the canteen record. A 20% reduction calculation is labelled a hypothetical scenario. Genpact data has no waste measurements; no values are inferred from order counts.

## Data disclosure

The bundled canteen sample is deterministic synthetic data. Genpact files are user-supplied. Keep measured results and source provenance explicit in academic reports.

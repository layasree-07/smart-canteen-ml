# Smart Canteen — Food Demand and Waste Prediction

An academic Streamlit and machine-learning application for exploring food demand and planning preparation. It supports a clearly synthetic canteen demonstration dataset and user-supplied Genpact Food Demand Forecasting tables. Demand records and preparation/waste records remain separate throughout the app.

## Problem statement

Canteens and food-service operations plan quantities before all demand is known. Too much preparation creates waste; too little can reduce service. Historical orders, meal and centre attributes, calendar patterns, price, and promotion activity can help estimate demand. This project provides inspectable data preparation, exploratory analysis, regression model comparison, and future demand estimates.

## Objectives

- Validate and inspect uploaded datasets before using them.
- Support daily canteen records and weekly Genpact order data.
- Explore demand by time, item, category, price, promotion, and fulfilment centre where source fields allow it.
- Train Linear Regression, Decision Tree, and Random Forest regressors with a chronological holdout.
- Report measured MAE, RMSE, and R²; persist the selected model with dataset schema metadata.
- Analyze waste only from canteen records containing prepared, sold, and wasted quantities.

## Existing and proposed systems

Manual planning often relies on rough averages and staff intuition, with no consistent way to evaluate prediction error. The proposed application combines transparent CSV validation, EDA, train/test evaluation, downloadable predictions, and a dashboard. It is a demonstration and decision-support tool, not an autonomous preparation system.

## Architecture

```text
app.py                           Streamlit pages, filters, session state, downloads
src/smart_canteen/data.py        Canteen schema validation, cleaning, diagnostics
src/smart_canteen/genpact.py     Genpact table validation and many-to-one joins
src/smart_canteen/features.py    Daily canteen calendar features and inference rows
src/smart_canteen/modeling.py    Time splits, model pipelines, metrics, Joblib, explainability
src/smart_canteen/analytics.py   Historical waste summaries and scenarios
src/smart_canteen/sample_data.py Deterministic synthetic canteen data generator
data/sample_canteen.csv          Synthetic demand/preparation/waste demonstration records
tests/                           Pytest checks for both data workflows and ML
docs/ML_WORKFLOW.md              Detailed processing and evaluation workflow
docs/VIVA_PREPARATION.md         Viva questions and concise answers
```

## Dataset sources and schema

### Bundled demonstration data

`data/sample_canteen.csv` has 1,200 synthetic rows across 240 dates and five items. It is generated locally and is **not real canteen history**. Preparation and waste values are synthetic demonstrations too. Do not use its model scores as evidence of real operational accuracy.

### User-supplied Genpact Food Demand Forecasting files

Upload `train.csv`, `meal_info.csv`, and `fulfilment_center_info.csv` in Dataset Management. Orders join to meal metadata by `meal_id` and centre metadata by `center_id`, with many-to-one validation. Duplicate metadata keys, missing required columns, invalid targets, and unmatched foreign keys are rejected.

Expected demand columns: `id`, `week`, `center_id`, `meal_id`, `checkout_price`, `base_price`, `emailer_for_promotion`, `homepage_featured`, and `num_orders`. Meal metadata: `meal_id`, `category`, `cuisine`. Centre metadata: `center_id`, `city_code`, `region_code`, `center_type`, and `op_area`.

The Genpact files represent historical weekly orders with meal and centre attributes. They do **not** include calendar dates, preparation totals, or food waste. No daily/monthly dates or waste quantities are fabricated from those rows. The source challenge and schema are described by [Analytics Vidhya's Genpact Food Demand Forecasting challenge](https://datahack.analyticsvidhya.com/contest/genpact-machine-learning-hackathon-1/) and a [dataset data dictionary](https://github.com/h-gokul/DemandPrediction).

### Separate waste records

Waste Analytics uses the synthetic canteen demonstration records by default. It can instead take a separately uploaded canteen CSV containing prepared and wasted quantities. Those records are not merged with Genpact orders. The app labels the selected waste source and historical metrics accordingly.

## Preprocessing and features

Canteen CSV diagnostics report shape, data types, missing values, and exact duplicates. Cleaning removes duplicates and invalid rows while reporting counts. Missing targets are never filled with invented values. `day_of_week` is derived from `date` to avoid contradictions.

For Genpact, metadata IDs must be unique and every order row must match one meal and one centre. The model uses week, centre and meal identifiers, prices, promotion flags, and joined metadata. `num_orders` is the target and is excluded from prediction input.

## Algorithms and evaluation

1. Linear Regression.
2. Decision Tree Regressor.
3. Random Forest Regressor.

Categorical values use one-hot encoding with unknown-category handling. Numeric data is imputed and scaled inside scikit-learn pipelines fitted only on training data. A chronological split reserves the latest 20% of unique dates or source weeks; all rows sharing one date/week stay together. The app reports holdout MAE, RMSE, and R² and selects the lowest-MAE model. Metrics are calculated at runtime; this README does not claim fixed accuracy. R² can be unstable or negative on a small holdout.

Tree feature importance is shown only for Decision Tree or Random Forest models. It is global impurity-based importance, not a causal explanation. Linear Regression is explicitly reported as not exposing this feature importance view.

## Application features

- Professional sidebar navigation, KPI cards, charts, filters, and responsive wide layout.
- Canteen CSV and three-file Genpact upload paths with previews, schema diagnostics, validation, cleaning, and CSV downloads.
- Daily/weekly/monthly demand where supported; item rankings and demand distribution.
- Genpact category, centre, price versus demand, and weekly analysis.
- Chronological model comparison, actual-versus-predicted chart, residuals, and applicable tree feature importance.
- Canteen future demand or Genpact future-week demand using known or user-entered inference features.
- Session-only prediction history and prediction CSV download.
- Separate historical waste KPIs, item comparison, trends, and a clearly labelled reduction scenario.
- Sample, cleaned data, merged demand, holdout prediction, active waste, and session prediction downloads.
- Local model save/load with schema metadata; retraining replaces active evaluation state.

## Results

There are no fixed scores in this document. Train through Model Training to obtain measured holdout metrics for the active dataset. Bundled synthetic scores demonstrate that the pipeline runs; use real history and multiple time periods before interpreting model quality.

## Installation and execution

Python 3.10–3.13 is recommended. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate`. Run automated checks with `pytest -q`.

Regenerate the synthetic sample with:

```bash
python -c "import sys; sys.path.insert(0, 'src'); from smart_canteen.sample_data import generate_sample; generate_sample('data/sample_canteen.csv')"
```

## Screenshots

Capture screenshots after launching the dashboard and training against the dataset intended for demonstration. Screenshots are not included yet.

## Limitations and future enhancements

- The bundled sample is synthetic and cannot demonstrate real-world generalization.
- One chronological holdout depends on the selected period; rolling-origin validation and a seasonal-naive baseline would improve evaluation.
- Genpact week numbers are not mapped to calendar months or dates. Future price and promotion inputs must be supplied.
- Genpact has no preparation/waste labels, so waste analytics require separate canteen records.
- Future work could include prediction intervals, drift monitoring, cost-sensitive preparation, real holiday calendars, and leakage-safe lag features.

## Contributors

Add verified team member names and contributions before submission. No names are assumed.

## Git hygiene

The synthetic sample and source are version-controlled. Uploaded private data and local model artifacts/metadata are ignored. Do not commit credentials or private canteen records.

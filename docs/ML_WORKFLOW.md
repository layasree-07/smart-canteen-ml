# Machine Learning Workflow

1. **Load and validate:** `smart_canteen.data` requires the documented CSV schema, parses date and numeric fields, normalizes holiday values, removes exact duplicates, and rejects invalid rows. `day_of_week` is derived from `date` so conflicting values cannot enter training.
2. **Engineer features:** `smart_canteen.features` derives month, day-of-year, and ISO week. Food item, weekday, holiday, temperature, and event are known at planning time. Actual sold/prepared/waste quantities are excluded from prediction features.
3. **Split chronologically:** all records sharing a date are grouped into one side of a date-based 80/20 split. Earlier dates train the pipeline; later dates are held out. This avoids random mixing of future dates into training.
4. **Fit preprocessing on training data:** categorical columns use most-frequent imputation and one-hot encoding with unknown-category handling. Numeric columns use median imputation and standard scaling. These transformers are part of each scikit-learn pipeline and are fit only during `.fit()` on training rows.
5. **Train candidates:** Linear Regression, a constrained Decision Tree Regressor, and a Random Forest Regressor are fit against `units_sold`.
6. **Evaluate:** the untouched chronological holdout produces MAE, RMSE, and R². Lowest MAE selects the displayed model. Metrics are calculated from the data actually uploaded or bundled; no results are hardcoded. Small datasets and changing seasonal conditions make estimates uncertain.
7. **Predict:** the form creates one future row from item, date, temperature, holiday, and event. The same learned pipeline encodes and predicts the row. Negative regression outputs are clamped to zero and the result is rounded to portions. Suggested preparation adds a clearly identified 5% buffer.
8. **Persist:** the selected pipeline can be saved and loaded with Joblib. The generated model is local and ignored by Git. Retrain after changing the dataset.

## Dataset note

`data/sample_canteen.csv` is synthetic. It is deterministic and designed to demonstrate relationships, not to claim real-world accuracy. For an academic report, keep holdout metrics from your own real observations separate from these synthetic demonstration results.

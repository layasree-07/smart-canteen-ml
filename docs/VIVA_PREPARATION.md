# ML Lab Viva Preparation

## Project in one minute

Smart Canteen is a Streamlit application that validates food-demand data, explores demand patterns, trains three regression models using a chronological holdout, and estimates future orders from information available at planning time. It also analyzes recorded waste from a separate canteen dataset. The sample canteen data is synthetic, and Genpact data is user-supplied; Genpact orders are never treated as prepared or wasted food.

## Questions and answers

### What problem does the project solve?

It supports food quantity planning by analyzing historical demand and comparing supervised regression models. It is a decision aid; users still apply local operational judgment.

### What is the target variable?

For the daily canteen schema the target is `units_sold`. For the Genpact weekly schema it is `num_orders`.

### Which algorithms are trained?

Linear Regression, Decision Tree Regressor, and Random Forest Regressor. They are compared on the same chronological holdout.

### Why use a time-based split?

Random splitting can let later observations influence training and make future-forecast evaluation optimistic. Holding out the latest dates or weeks better approximates forecasting later demand.

### How do you prevent data leakage?

Preprocessing is inside each scikit-learn pipeline and is fitted on the training split only. Actual sales/orders and preparation/waste quantities are not inference features. All rows from a date or week stay together in one split.

### Why one-hot encode categories?

The regressors need numeric inputs. One-hot encoding represents categories without imposing a false numeric order, and unknown future categories are safely ignored by the encoder.

### What are MAE, RMSE, and R-squared?

MAE is average absolute error in order/portion units. RMSE penalizes larger errors more strongly. R-squared compares explained variance with a constant-mean reference and can be negative on a holdout.

### How is the best model selected?

The app selects the candidate with the lowest measured holdout MAE. It displays all candidate metrics so the choice is inspectable.

### What does Genpact contribute?

It supplies weekly order data plus meal and fulfilment-centre metadata. `meal_id` and `center_id` join those tables to each demand row. The tables do not supply actual food prepared or wasted.

### Why are Genpact and canteen waste records separate?

Order counts are not preparation quantities, and they do not measure leftovers. Mixing them would fabricate waste labels. Waste calculations therefore require explicit canteen prepared/sold/waste fields.

### What is feature importance?

For tree estimators the dashboard shows impurity-based global feature importance using transformed pipeline feature names. It indicates which features the fitted trees used for splits; it does not prove cause and effect. Linear Regression does not expose this tree importance measure.

### What does the 5% buffer mean?

It is a transparent example planning margin applied after the demand prediction. It is not a model estimate of waste and should be adjusted based on local policy.

### What are the dataset limitations?

The bundled daily sample is synthetic and cannot demonstrate real-world accuracy. Genpact provides week indices, not calendar dates, and future price/promotion inputs must be supplied. A single holdout is sensitive to time period; rolling-origin evaluation and more real history would improve confidence.

### How could the project improve?

Collect real operational data, evaluate across multiple chronological folds, add a seasonal-naive baseline, monitor drift, and report prediction intervals and cost-sensitive shortage/waste trade-offs.

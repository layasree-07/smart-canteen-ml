"""Streamlit dashboard for demand forecasting and separate waste analysis."""
from pathlib import Path
import sys
from datetime import date, timedelta

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from smart_canteen.analytics import potential_reduction, waste_by_item, waste_summary
from smart_canteen.data import (DatasetValidationError, clean_canteen_data,
                                dataset_diagnostics, load_dataset)
from smart_canteen.features import prediction_row
from smart_canteen.genpact import GenpactValidationError, merge_uploaded_genpact
from smart_canteen.modeling import (genpact_prediction_row, load_model,
                                    load_model_metadata, model_feature_importance, predict_demand,
                                    prediction_explanation, save_model,
                                    train_and_compare, train_genpact_and_compare)

DATA_PATH = ROOT / "data" / "sample_canteen.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
PAGES = ["Home / Overview", "Dataset Management", "Exploratory Data Analysis",
         "Model Training", "Model Performance", "Demand Prediction",
         "Waste Analytics", "About Project"]

st.set_page_config(page_title="Smart Canteen | Demand & Waste", page_icon="🍽️", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.7rem; padding-bottom: 2rem; max-width: 1500px;}
  [data-testid="stMetric"] {background:#f7f9fc;border:1px solid #e3e8ef;padding:15px 18px;border-radius:12px;}
  h1,h2,h3 {letter-spacing:-.02em;}
  [data-testid="stSidebar"] {background:#f7f9fc;}
  div[data-testid="stDataFrame"] {border:1px solid #e6eaf0;border-radius:10px;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🍽️ Smart Canteen")
st.sidebar.caption("Demand forecasting · waste insights")
page = st.sidebar.radio("Workspace", PAGES, key="nav_page")


def reset_model_state():
    for key in ("model", "model_name", "model_schema", "metrics", "holdout_predictions"):
        st.session_state.pop(key, None)


if "canteen_df" not in st.session_state:
    st.session_state.canteen_df = load_dataset(DATA_PATH)
    st.session_state.canteen_source = "Synthetic demonstration records"
if "waste_df" not in st.session_state:
    st.session_state.waste_df = st.session_state.canteen_df.copy()
    st.session_state.waste_source = "Synthetic demonstration waste records"
if "demand_df" not in st.session_state:
    st.session_state.demand_df = st.session_state.canteen_df
    st.session_state.demand_schema = "canteen"
    st.session_state.demand_source = st.session_state.canteen_source
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

demand_df = st.session_state.demand_df
schema = st.session_state.demand_schema
waste_df = st.session_state.waste_df


def show_profile(frame: pd.DataFrame, label: str):
    st.subheader(label)
    details = dataset_diagnostics(frame)
    a, b, c = st.columns(3)
    a.metric("Rows", f"{details['rows']:,}")
    b.metric("Columns", details["columns"])
    c.metric("Exact duplicate rows", f"{details['duplicate_rows']:,}")
    left, right = st.columns(2)
    left.dataframe(pd.DataFrame({"dtype": details["dtypes"]}), width="stretch")
    right.dataframe(pd.DataFrame({"missing values": details["missing"]}), width="stretch")


def show_kpis(frame):
    if schema == "genpact":
        cols = st.columns(4)
        cols[0].metric("Historical orders", f"{int(frame.num_orders.sum()):,}")
        cols[1].metric("Weekly records", f"{len(frame):,}")
        cols[2].metric("Fulfilment centres", frame.center_id.nunique())
        cols[3].metric("Meal items", frame.meal_id.nunique())
    else:
        summary = waste_summary(frame)
        cols = st.columns(4)
        cols[0].metric("Prepared portions", f"{summary['prepared']:,}")
        cols[1].metric("Sold portions", f"{summary['sold']:,}")
        cols[2].metric("Recorded waste", f"{summary['wasted']:,}")
        cols[3].metric("Waste rate", f"{summary['waste_percent']:.1f}%")


def filtered_demand(frame):
    view = frame.copy()
    if schema == "genpact":
        week_min, week_max = int(view.week.min()), int(view.week.max())
        lo, hi = st.sidebar.slider("Week range", week_min, week_max, (week_min, week_max))
        view = view[view.week.between(lo, hi)]
        centers = sorted(view.center_id.unique().tolist())
        chosen_centers = st.sidebar.multiselect("Centres", centers, default=centers)
        view = view[view.center_id.isin(chosen_centers)]
        meals = sorted(view.meal_id.unique().tolist())
        chosen_meals = st.sidebar.multiselect("Meal IDs", meals, default=meals)
        return view[view.meal_id.isin(chosen_meals)]
    min_date, max_date = view.date.min().date(), view.date.max().date()
    date_range = st.sidebar.date_input("Date range", (min_date, max_date), key="filter_dates")
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        view = view[view.date.dt.date.between(date_range[0], date_range[1])]
    items = sorted(view.food_item.unique().tolist())
    selected = st.sidebar.multiselect("Food items", items, default=items)
    return view[view.food_item.isin(selected)]


if page == "Home / Overview":
    st.title("Food demand, planned with evidence")
    st.caption("Explore historical demand, compare genuine ML models, and keep preparation and waste records distinct from order forecasts.")
    if schema == "genpact":
        st.info(f"Demand source: **{st.session_state.demand_source}** · Genpact weekly order history. It has no preparation or waste quantities.")
    else:
        source_kind = "Synthetic demonstration" if "Synthetic" in st.session_state.demand_source else "Uploaded canteen data"
        st.info(f"Demand source: **{source_kind}** · {st.session_state.demand_source}")
    show_kpis(demand_df)
    st.subheader("Demand history")
    if schema == "genpact":
        st.line_chart(demand_df.groupby("week").num_orders.sum(), height=320)
        st.caption("Weekly demand across the currently selected centre and meal records. The source has week numbers, not calendar dates.")
    else:
        st.line_chart(demand_df.groupby("date").units_sold.sum(), height=320)
        st.caption("Daily recorded portions sold across the active food items.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Most ordered items")
        key = "meal_id" if schema == "genpact" else "food_item"
        target = "num_orders" if schema == "genpact" else "units_sold"
        st.bar_chart(demand_df.groupby(key)[target].sum().sort_values(ascending=False).head(10))
    with c2:
        st.subheader("Waste records are separate")
        st.metric("Active waste source", st.session_state.waste_source)
        st.caption("Genpact demand rows are never treated as prepared or wasted food. Upload separate canteen preparation records on Waste Analytics.")

elif page == "Dataset Management":
    st.title("Dataset Management")
    st.write("Choose a supported data path. Genpact order demand and canteen preparation/waste data are loaded separately.")
    mode = st.radio("Dataset type", ["Canteen records", "Genpact three-file demand dataset"], horizontal=True,
                    index=1 if schema == "genpact" else 0, key="dataset_mode")
    if mode == "Canteen records":
        st.caption("Expected columns: date, food_item, day_of_week, is_holiday, temperature, special_event, units_sold, prepared_quantity, waste_quantity.")
        uploaded = st.file_uploader("Upload a canteen CSV", type=["csv"], key="canteen_upload")
        if uploaded:
            try:
                raw = pd.read_csv(uploaded)
                show_profile(raw, "Uploaded file diagnostics")
                try:
                    clean, report = clean_canteen_data(raw)
                    st.success(f"Cleaning preview: removed {report['duplicates_removed']} exact duplicate(s) and {report['invalid_rows_removed']} invalid/missing row(s); {report['rows_kept']} remain.")
                    st.dataframe(clean.head(25), width="stretch")
                    st.download_button("Download cleaned canteen CSV", clean.to_csv(index=False).encode("utf-8"),
                                       "cleaned_canteen.csv", "text/csv")
                    if st.button("Use cleaned canteen data for demand", type="primary"):
                        st.session_state.canteen_df = clean
                        st.session_state.canteen_source = f"Uploaded canteen file: {uploaded.name}"
                        st.session_state.demand_df = clean
                        st.session_state.demand_schema = "canteen"
                        st.session_state.demand_source = st.session_state.canteen_source
                        reset_model_state()
                        st.success("Canteen records are now active for demand analysis and training.")
                except DatasetValidationError as exc:
                    st.error(f"Validation failed: {exc}")
            except Exception as exc:
                st.error(f"Could not read this CSV: {exc}")
        st.download_button("Download synthetic canteen sample", DATA_PATH.read_bytes(), "sample_canteen.csv", "text/csv")
    else:
        st.info("Upload the three related files. Joins are validated as many-to-one using meal_id and center_id; missing keys or duplicate metadata IDs are rejected.")
        a, b, c = st.columns(3)
        with a:
            train_file = st.file_uploader("train.csv", type=["csv"], key="gen_train")
        with b:
            meal_file = st.file_uploader("meal_info.csv", type=["csv"], key="gen_meals")
        with c:
            centre_file = st.file_uploader("fulfilment_center_info.csv", type=["csv"], key="gen_centres")
        if train_file and meal_file and centre_file:
            try:
                frames = [pd.read_csv(f) for f in (train_file, meal_file, centre_file)]
                for frame, label in zip(frames, ["train.csv", "meal_info.csv", "fulfilment_center_info.csv"]):
                    show_profile(frame, f"{label} diagnostics")
                merged = merge_uploaded_genpact(train_file.getvalue(), meal_file.getvalue(), centre_file.getvalue())
                st.success(f"Merged {len(merged):,} demand rows. Demand remains separate from preparation and waste records.")
                st.dataframe(merged.head(25), width="stretch")
                st.download_button("Download merged demand CSV", merged.to_csv(index=False).encode("utf-8"),
                                   "genpact_demand_merged.csv", "text/csv")
                if st.button("Use merged Genpact data for demand", type="primary"):
                    st.session_state.demand_df = merged
                    st.session_state.demand_schema = "genpact"
                    st.session_state.demand_source = "User-supplied Genpact train + meal + centre tables (provenance not verified)"
                    reset_model_state()
                    st.success("Genpact demand records are active. Waste analytics still use the separate canteen waste source.")
            except (GenpactValidationError, Exception) as exc:
                st.error(f"Genpact dataset validation failed: {exc}")
    st.divider()
    show_profile(demand_df, f"Active demand dataset · {st.session_state.demand_source}")

elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    view = filtered_demand(demand_df)
    if view.empty:
        st.warning("No rows match the selected filters.")
    else:
        demand_col = "num_orders" if schema == "genpact" else "units_sold"
        item_col = "meal_id" if schema == "genpact" else "food_item"
        st.caption(f"EDA filters applied · {len(view):,} of {len(demand_df):,} records")
        daily_label = "Weekly demand by source week" if schema == "genpact" else "Daily food demand"
        st.subheader(daily_label)
        period_col = "week" if schema == "genpact" else "date"
        st.line_chart(view.groupby(period_col)[demand_col].sum())
        st.caption("This chart sums the target quantity at the dataset's native time grain.")
        if schema == "canteen":
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Weekly demand")
                st.line_chart(view.assign(week=view.date.dt.to_period("W").dt.start_time).groupby("week")[demand_col].sum())
            with c2:
                st.subheader("Monthly demand")
                st.bar_chart(view.assign(month=view.date.dt.to_period("M").astype(str)).groupby("month")[demand_col].sum())
        else:
            st.info("The Genpact files provide week numbers without a calendar-year/date field, so monthly totals cannot be derived reliably. The weekly chart preserves the source time grain.")
        c1, c2 = st.columns(2)
        popular = view.groupby(item_col)[demand_col].sum().sort_values(ascending=False)
        with c1:
            st.subheader("Top 10 popular items")
            st.bar_chart(popular.head(10))
        with c2:
            st.subheader("Lowest-demand items")
            st.bar_chart(popular.tail(10).sort_values())
        if schema == "genpact":
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Meal category demand")
                st.bar_chart(view.groupby("category").num_orders.sum().sort_values(ascending=False))
            with c2:
                st.subheader("Centre-wise demand")
                st.bar_chart(view.groupby("center_id").num_orders.sum().sort_values(ascending=False))
            st.subheader("Checkout price versus demand")
            st.scatter_chart(view, x="checkout_price", y="num_orders", color="category")
            st.caption("Each dot is an item-centre-week row; discount, promotions, and centre scale can also affect the relationship.")
            numeric = ["week", "checkout_price", "base_price", "emailer_for_promotion", "homepage_featured", "num_orders", "op_area"]
        else:
            st.subheader("Actual waste by item")
            st.bar_chart(waste_by_item(view).set_index("food_item").wasted)
            st.caption("Waste values are shown only for the canteen dataset, which explicitly records preparation and waste.")
            numeric = ["temperature", "units_sold", "prepared_quantity", "waste_quantity", "is_holiday"]
        st.subheader("Demand distribution")
        demand_bins = view[demand_col].value_counts(bins=20, sort=False)
        demand_bins.index = demand_bins.index.astype(str)
        st.bar_chart(demand_bins)
        st.subheader("Correlation heatmap")
        corr_cols = [c for c in numeric if c in view and pd.api.types.is_numeric_dtype(view[c])]
        if len(corr_cols) > 1:
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.heatmap(view[corr_cols].corr(), annot=True, cmap="vlag", center=0, ax=ax)
            st.pyplot(fig)
            plt.close(fig)
        st.subheader("Statistical summary")
        st.dataframe(view.groupby(item_col)[demand_col].describe(), width="stretch")

elif page in ("Model Training", "Model Performance"):
    st.title("Model Training" if page == "Model Training" else "Model Performance & Explainability")
    st.write("Three scikit-learn regressors are evaluated using an ordered holdout: the latest 20% of unique dates or source weeks. Preprocessing fits on training data only.")
    if page == "Model Training":
        if st.button("Retrain all models", type="primary"):
            try:
                with st.spinner("Fitting Linear Regression, Decision Tree, and Random Forest…"):
                    output = train_genpact_and_compare(demand_df) if schema == "genpact" else train_and_compare(demand_df)
                metrics, predictions, model, name = output
                st.session_state.model = model
                st.session_state.model_name = name
                st.session_state.model_schema = schema
                st.session_state.metrics = metrics
                st.session_state.holdout_predictions = predictions
                save_model(model, MODEL_PATH, {"schema": schema, "model_name": name})
                st.success(f"Selected {name} by lowest holdout MAE. Model saved locally.")
            except (ValueError, KeyError) as exc:
                st.error(str(exc))
    if "metrics" in st.session_state and st.session_state.get("model_schema") == schema:
        metrics = st.session_state.metrics
        st.dataframe(metrics.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}), width="stretch")
        chart_metrics = metrics.set_index("model")[["MAE", "RMSE", "R2"]]
        st.subheader("Algorithm comparison")
        st.bar_chart(chart_metrics)
        st.caption(f"Best on this holdout: **{st.session_state.model_name}**, chosen by lowest MAE. MAE and RMSE are in orders/portions; higher R² indicates more variance explained on this holdout.")
        predictions = st.session_state.holdout_predictions
        st.download_button("Download holdout predictions CSV", predictions.to_csv(index=False).encode("utf-8"),
                           "holdout_predictions.csv", "text/csv")
        if page == "Model Performance":
            st.subheader("Actual versus predicted")
            actual_column = "num_orders" if schema == "genpact" else "units_sold"
            comparison = predictions.groupby("week" if schema == "genpact" else "date")[
                [actual_column, "predicted_demand"]].sum()
            st.line_chart(comparison)
            st.subheader("Residual analysis · actual minus predicted")
            residuals = predictions.copy()
            actual_col = "num_orders" if schema == "genpact" else "units_sold"
            residuals["residual"] = residuals[actual_col] - residuals.predicted_demand
            st.scatter_chart(residuals, x="predicted_demand", y="residual")
            fig, ax = plt.subplots(figsize=(8, 3.5))
            sns.histplot(residuals.residual, kde=True, ax=ax)
            ax.set_xlabel("Residual (actual − predicted)")
            st.pyplot(fig)
            plt.close(fig)
            st.subheader("Feature importance")
            importance = model_feature_importance(st.session_state.model)
            if importance is None:
                st.info("The selected Linear Regression model does not expose tree feature importance. No importance chart is claimed for it.")
            else:
                st.bar_chart(importance.head(20).set_index("feature").importance)
                st.caption("Impurity-based global importance from the selected tree model. These values describe model splits, not causal effects.")
            st.dataframe(predictions.head(100), width="stretch")
    else:
        st.info("Train a model for the active demand dataset first. Changing datasets clears the previous evaluation.")
    if MODEL_PATH.exists():
        with st.expander("Model artifact"):
            st.caption("The local Joblib file is generated from a trained model. Only load artifacts you created and trust.")
            if st.button("Load saved model for active dataset"):
                try:
                    loaded = load_model(MODEL_PATH)
                    metadata = load_model_metadata(MODEL_PATH)
                    if metadata is None:
                        st.error("Saved model metadata is missing. Retrain to create a versioned artifact.")
                    elif metadata.get("schema") != schema:
                        st.error(f"Saved model expects the {metadata.get('schema')} dataset, while the active data is {schema}.")
                    else:
                        st.session_state.model = loaded
                        st.session_state.model_schema = metadata["schema"]
                        st.session_state.model_name = metadata["model_name"]
                        st.success("Saved model loaded for this session.")
                except Exception as exc:
                    st.error(f"Could not load saved model: {exc}")

elif page == "Demand Prediction":
    st.title("Demand Prediction")
    if "model" not in st.session_state or st.session_state.get("model_schema") != schema:
        st.info("Train a model for the active dataset first. Future actual demand is never a model input.")
    elif schema == "canteen":
        with st.form("canteen_prediction"):
            item = st.selectbox("Food item", sorted(demand_df.food_item.unique()))
            future_date = st.date_input("Prediction date", value=date.today() + timedelta(days=1))
            temperature = st.number_input("Expected temperature (°C)", -10.0, 55.0, 25.0)
            holiday = st.checkbox("Holiday")
            event = st.text_input("Special event", "None")
            submitted = st.form_submit_button("Predict demand", type="primary")
        if submitted:
            row = prediction_row(item, future_date, temperature, holiday, event)
            value = predict_demand(st.session_state.model, row)
            prepared = round(value * 1.05)
            prediction = {"date": str(future_date), "food_item": item, "predicted_demand": value,
                          "recommended_preparation": prepared, "model": st.session_state.model_name,
                          "dataset_schema": schema}
            st.session_state.prediction_history.append(prediction)
            st.metric("Predicted demand", f"{value} portions")
            st.metric("Recommended preparation", f"{prepared} portions", f"{prepared-value} portion planning buffer")
            demand_band = "low" if value < demand_df.units_sold.quantile(.33) else "high" if value > demand_df.units_sold.quantile(.67) else "typical"
            st.write(f"Expected demand category: **{demand_band.title()}**, compared with the active dataset's demand distribution.")
            st.caption(f"Estimate uses item={item}, date={future_date}, weekday={pd.Timestamp(future_date).day_name()}, temperature={temperature:.1f} °C, holiday={holiday}, and event={event or 'None'}. The buffer is a planning convention, not an ML estimate of waste.")
    else:
        st.warning("Genpact rows contain demand, price, promotion, centre, and meal features. They do not contain calendar dates or weather.")
        meals = demand_df[["meal_id", "category", "cuisine"]].drop_duplicates().sort_values("meal_id")
        centres = demand_df[["center_id", "city_code", "region_code", "center_type", "op_area"]].drop_duplicates().sort_values("center_id")
        with st.form("genpact_prediction"):
            meal_id = st.selectbox("Meal", meals.meal_id.tolist(), format_func=lambda mid: f"{mid} · {meals.loc[meals.meal_id == mid, 'category'].iloc[0]} / {meals.loc[meals.meal_id == mid, 'cuisine'].iloc[0]}")
            center_id = st.selectbox("Fulfilment centre", centres.center_id.tolist())
            week = st.number_input("Future week number", int(demand_df.week.max()) + 1, int(demand_df.week.max()) + 52, int(demand_df.week.max()) + 1)
            defaults = demand_df[(demand_df.meal_id == meal_id) & (demand_df.center_id == center_id)]
            fallback = demand_df[demand_df.meal_id == meal_id]
            base_price = float((defaults if not defaults.empty else fallback).base_price.median())
            checkout_price = st.number_input("Expected checkout price", min_value=0.0, value=base_price, step=1.0)
            base_price = st.number_input("Base price", min_value=0.0, value=base_price, step=1.0, key="gen_base")
            emailer = st.checkbox("Email promotion")
            featured = st.checkbox("Homepage featured")
            submitted = st.form_submit_button("Predict weekly orders", type="primary")
        if submitted:
            row = genpact_prediction_row(demand_df, week, center_id, meal_id, checkout_price,
                                         base_price, emailer, featured)
            value = predict_demand(st.session_state.model, row)
            prep = round(value * 1.05)
            label = "low" if value < demand_df.num_orders.quantile(.33) else "high" if value > demand_df.num_orders.quantile(.67) else "typical"
            explanation = prediction_explanation(st.session_state.model, row, model_feature_importance(st.session_state.model))
            st.metric("Predicted weekly orders", f"{value:,}")
            st.metric("Suggested planning quantity", f"{prep:,}", f"{prep-value} order planning buffer")
            st.write(f"Expected demand category: **{label.title()}** relative to the training data's order distribution.")
            st.caption(explanation)
            st.session_state.prediction_history.append({"week": int(week), "center_id": int(center_id),
                                                        "meal_id": int(meal_id), "predicted_demand": value,
                                                        "recommended_preparation": prep,
                                                        "category": label, "model": st.session_state.model_name,
                                                        "dataset_schema": schema})
    if st.session_state.prediction_history:
        st.subheader("Prediction history · this session")
        history = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history, width="stretch")
        st.download_button("Download prediction history CSV", history.to_csv(index=False).encode("utf-8"),
                           "prediction_history.csv", "text/csv")

elif page == "Waste Analytics":
    st.title("Food Waste Analytics")
    st.info("Waste analysis uses only the separate canteen preparation/waste dataset below. Genpact demand records do not contain these quantities.")
    st.caption(f"Current waste source: **{st.session_state.waste_source}**")
    upload = st.file_uploader("Upload canteen preparation and waste CSV", type=["csv"], key="waste_upload")
    if upload:
        try:
            raw = pd.read_csv(upload)
            show_profile(raw, "Waste upload diagnostics")
            clean, report = clean_canteen_data(raw)
            st.success(f"Ready for waste analysis: {report['rows_kept']} row(s), {report['duplicates_removed']} duplicate(s) and {report['invalid_rows_removed']} invalid row(s) removed.")
            if st.button("Use uploaded records for waste analysis", type="primary"):
                st.session_state.waste_df = clean
                st.session_state.waste_source = f"Uploaded canteen records: {upload.name}"
                st.rerun()
        except (DatasetValidationError, Exception) as exc:
            st.error(f"Waste upload rejected: {exc}")
    waste_df = st.session_state.waste_df
    summary = waste_summary(waste_df)
    st.caption("Historical recorded quantities; these metrics are not estimates of future waste.")
    cols = st.columns(4)
    cols[0].metric("Prepared", f"{summary['prepared']:,}")
    cols[1].metric("Sold", f"{summary['sold']:,}")
    cols[2].metric("Wasted", f"{summary['wasted']:,}")
    cols[3].metric("Wastage", f"{summary['waste_percent']:.1f}%")
    by_item = waste_by_item(waste_df)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Food-wise waste")
        st.bar_chart(by_item.set_index("food_item").wasted)
    with c2:
        st.subheader("Waste rate by item")
        st.bar_chart(by_item.set_index("food_item").waste_percent)
    st.dataframe(by_item, width="stretch")
    st.subheader("Historical waste trend")
    st.line_chart(waste_df.groupby("date").waste_quantity.sum())
    if not by_item.empty:
        st.warning(f"Highest recorded waste: {by_item.iloc[0].food_item} ({int(by_item.iloc[0].wasted):,} portions). Review batch size and recent demand before changing preparation.")
    st.info(f"Illustrative opportunity: reducing recorded waste by 20% would correspond to {potential_reduction(waste_df):,} portions. This scenario is not a forecast.")
    st.download_button("Download active waste records", waste_df.to_csv(index=False).encode("utf-8"),
                       "waste_records.csv", "text/csv")

else:
    st.title("About Smart Canteen")
    st.markdown("""### Problem and objective
    Weekly or daily food demand varies by meal, location, time, promotion, price, weather, and calendar effects. This application explores history and trains supervised regressors to support planning.

    ### Dataset sources and separation
    The bundled canteen file is deterministic **synthetic demonstration data**, including synthetic preparation and waste quantities. The optional Genpact Food Demand Forecasting files are user-supplied historical order demand plus meal and fulfilment-centre metadata. Genpact records contain no actual preparation or waste totals. Waste analysis always uses the separate canteen record path.

    ### Algorithms and evaluation
    Linear Regression, Decision Tree Regressor, and Random Forest Regressor use one-hot categorical encoding and train-fitted numeric imputation/scaling. The newest 20% of unique dates/weeks form the holdout. MAE, RMSE, and R² are computed from model predictions; the lowest-MAE candidate is selected.

    ### Limitations
    Weekly Genpact data has no calendar dates or weather fields, so the app does not create monthly or daily labels for it. Promotion and prices at a future week must be supplied by the user. Synthetic sample metrics are not real-world performance. One holdout is sensitive to time shifts; validate over multiple periods before operational use.

    ### Contributors
    Add verified contributors before submission. No names are assumed.""")

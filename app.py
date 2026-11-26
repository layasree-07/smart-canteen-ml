"""Streamlit interface for Smart Canteen."""
from pathlib import Path
import sys
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from smart_canteen.data import load_dataset, DatasetValidationError
from smart_canteen.analytics import waste_summary, waste_by_item, potential_reduction
from smart_canteen.features import prediction_row
from smart_canteen.modeling import train_and_compare, save_model, predict_demand

DATA_PATH = ROOT / "data" / "sample_canteen.csv"
st.set_page_config(page_title="Smart Canteen", page_icon="🍽️", layout="wide")
st.markdown("<style>.block-container{padding-top:1.8rem}.metric-card{border:1px solid #e6eaf0;border-radius:12px;padding:1rem}</style>", unsafe_allow_html=True)
st.sidebar.title("🍽️ Smart Canteen")
page = st.sidebar.radio("Navigate", ["Home / Overview", "Dataset Management", "Exploratory Data Analysis",
                                      "Model Training", "Demand Prediction", "Waste Analytics", "About Project"])

if "data" not in st.session_state:
    try:
        st.session_state.data = load_dataset(DATA_PATH)
        st.session_state.data_source = "Synthetic demonstration data"
    except Exception as exc:
        st.error(f"Could not load sample data: {exc}")
        st.stop()
df = st.session_state.data

def metric_row(summary):
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Prepared", "Sold", "Waste", "Waste rate"],
                                 [summary["prepared"], summary["sold"], summary["wasted"], f"{summary['waste_percent']:.1f}%"]):
        col.metric(label, value)

if page == "Home / Overview":
    st.title("Smart Canteen — Food Demand & Waste Prediction")
    st.caption("Plan preparation with historical patterns and transparent machine learning.")
    st.info(f"Current source: **{st.session_state.data_source}**. The bundled sample is fully synthetic; it is not real canteen data.")
    metric_row(waste_summary(df))
    daily = df.groupby("date", as_index=False).units_sold.sum()
    st.subheader("Daily sales history")
    st.line_chart(daily.set_index("date").units_sold, height=300)
    st.write("Use Dataset Management to upload records, Model Training to compare regressors, then Demand Prediction to estimate future quantities.")
elif page == "Dataset Management":
    st.title("Dataset Management")
    st.write("CSV must include date, food_item, day_of_week, is_holiday, temperature, special_event, units_sold, prepared_quantity, and waste_quantity.")
    upload = st.file_uploader("Upload canteen CSV", type=["csv"])
    if upload:
        try:
            candidate = load_dataset(upload.getvalue())
            st.session_state.data = candidate
            st.session_state.data_source = f"Uploaded file: {upload.name}"
            st.success(f"Loaded {len(candidate):,} valid rows. Exact duplicates were removed; day of week is derived from date.")
            df = candidate
        except (DatasetValidationError, Exception) as exc:
            st.error(f"Upload rejected: {exc}")
    st.caption(f"Active source: {st.session_state.data_source} · {len(df):,} rows")
    st.dataframe(df.head(20), use_container_width=True)
    st.download_button("Download synthetic sample CSV", DATA_PATH.read_bytes(), "sample_canteen.csv", "text/csv")
elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    left, right = st.columns(2)
    with left:
        st.subheader("Weekly demand")
        weekly = df.assign(week=df.date.dt.to_period("W").dt.start_time).groupby("week").units_sold.sum()
        st.line_chart(weekly)
    with right:
        st.subheader("Popularity by item")
        st.bar_chart(df.groupby("food_item").units_sold.sum().sort_values(ascending=False))
    left, right = st.columns(2)
    with left:
        st.subheader("Demand by weekday")
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        st.bar_chart(df.groupby("day_of_week").units_sold.mean().reindex(order))
    with right:
        st.subheader("Actual waste by item")
        st.bar_chart(waste_by_item(df).set_index("food_item").wasted)
    st.subheader("Numeric correlation")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(df[["temperature", "units_sold", "prepared_quantity", "waste_quantity", "is_holiday"]].corr(), annot=True, cmap="vlag", center=0, ax=ax)
    st.pyplot(fig)
    st.subheader("Descriptive summary")
    st.dataframe(df.groupby("food_item")[ ["units_sold", "prepared_quantity", "waste_quantity"]].describe(), use_container_width=True)
elif page == "Model Training":
    st.title("Train and Compare Demand Models")
    st.write("Rows are split chronologically by date; every item on the same date stays in the same split. Preprocessing is fitted only on training rows.")
    if st.button("Train models", type="primary"):
        try:
            with st.spinner("Fitting Linear Regression, Decision Tree, and Random Forest…"):
                metrics, predictions, model, name = train_and_compare(df)
            st.session_state.model = model
            st.session_state.model_name = name
            save_model(model, ROOT / "models" / "best_model.joblib")
            st.success(f"Selected {name} by lowest holdout MAE. Saved locally to models/best_model.joblib.")
            st.dataframe(metrics.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}"}), use_container_width=True)
            st.caption("Metrics are measured on the latest time-ordered holdout. R² can be unstable on small or low-variance test sets.")
            st.subheader("Actual vs predicted (selected model)")
            plot_df = predictions.set_index("date")[["units_sold", "predicted_demand"]]
            st.line_chart(plot_df)
            st.dataframe(predictions.head(30), use_container_width=True)
        except ValueError as exc:
            st.error(str(exc))
    elif "model" in st.session_state:
        st.info(f"Current session model: {st.session_state.model_name}. Retrain after changing data.")
    else:
        st.info("Train to calculate real holdout metrics and enable future predictions.")
elif page == "Demand Prediction":
    st.title("Future Demand Prediction")
    st.warning("Predictions require a model trained on the active dataset. Historical sales are never entered as future inputs.")
    if "model" not in st.session_state:
        st.info("Open Model Training and train a model first.")
    else:
        with st.form("prediction_form"):
            item = st.selectbox("Food item", sorted(df.food_item.unique()))
            future_date = st.date_input("Future date", value=pd.Timestamp.today().date() + pd.Timedelta(days=1))
            temperature = st.number_input("Expected temperature (°C)", -10.0, 55.0, 25.0)
            holiday = st.checkbox("Holiday")
            event = st.text_input("Special event", value="None")
            submitted = st.form_submit_button("Predict demand", type="primary")
        if submitted:
            try:
                features = prediction_row(item, future_date, temperature, holiday, event)
                demand = predict_demand(st.session_state.model, features)
                prep = round(demand * 1.05)
                st.metric("Predicted demand", f"{demand} portions")
                st.metric("Suggested preparation", f"{prep} portions", help="Adds a 5% planning buffer; adjust to local policy.")
                st.write(f"Estimated buffer: **{prep-demand}** portions. No actual future sales are used. Model: {st.session_state.model_name}.")
                st.caption("Explanation: this estimate uses the selected item, weekday, month/week/day of year, holiday flag, temperature and event, learned from the model's historical training records.")
            except (ValueError, TypeError) as exc:
                st.error(f"Could not calculate prediction: {exc}")
elif page == "Waste Analytics":
    st.title("Food Waste Analytics")
    summary = waste_summary(df)
    metric_row(summary)
    st.caption("These are actual recorded historical quantities in the active dataset. Future waste is not inferred here.")
    by_item = waste_by_item(df)
    left, right = st.columns(2)
    with left:
        st.subheader("Historical waste by item")
        st.bar_chart(by_item.set_index("food_item").wasted)
    with right:
        st.subheader("Historical waste rate by item")
        st.bar_chart(by_item.set_index("food_item").waste_percent)
    st.dataframe(by_item, use_container_width=True)
    st.info(f"Illustrative opportunity: a 20% reduction from recorded waste would avoid about {potential_reduction(df)} portions. This is a planning scenario, not a forecast.")
    daily_waste = df.groupby("date").waste_quantity.sum()
    st.subheader("Daily historical waste trend")
    st.line_chart(daily_waste)
    if not by_item.empty:
        st.write(f"Highest total recorded waste: **{by_item.iloc[0].food_item}** ({int(by_item.iloc[0].wasted)} portions). Review portion planning and demand patterns for this item.")
else:
    st.title("About the Project")
    st.markdown("""### Problem and proposed solution
    Canteens must prepare ahead of service while demand varies by menu item, weekday, season, weather, holidays, and events. This application explores those patterns and compares supervised regressors to support planning.

    ### Genuine machine learning
    Linear Regression, Decision Tree Regressor, and Random Forest Regressor are trained on the active dataset. Categorical fields are one-hot encoded, numeric fields are imputed and scaled inside a scikit-learn pipeline. The newest dates form a holdout set, and the model with the lowest holdout MAE is selected.

    ### Dataset disclosure
    The bundled records are reproducibly generated synthetic demonstration data. Upload real local records to analyze your canteen; uploaded data remains in the current app session and is not sent to a service.

    ### Limitations and next steps
    Synthetic patterns do not establish performance on a real canteen. A single holdout is sensitive to seasonal changes; use multiple seasons, compare against a seasonal-naive baseline, and monitor errors before operational use. Future work can include menu price, stockouts, lagged sales, calendar sources, and cost-aware over/under-preparation.

    ### Contributors
    Add verified team names here before submission. No contributor names are assumed.""")

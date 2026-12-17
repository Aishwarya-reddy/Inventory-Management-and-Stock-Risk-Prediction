
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Load the trained model
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "xgboost_stock_risk_model.pkl"
)

st.set_page_config(
    page_title="Stock Risk Prediction",
    page_icon="📦",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("📦 Stock Risk Prediction System")
st.write(
    "Predict whether an inventory item is at risk of "
    "stockout or overstock using the trained XGBoost model."
)

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = load_model()

st.subheader("Enter Inventory Details")

with st.form("stock_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        current_stock = st.number_input(
            "Current Stock (units)", min_value=0.0, value=100.0
        )
        avg_daily_demand = st.number_input(
            "Average Daily Demand", min_value=0.0, value=10.0
        )
        lead_time_days = st.number_input(
            "Lead Time (days)", min_value=0.0, value=5.0
        )
        reorder_point = st.number_input(
            "Reorder Point", min_value=0.0, value=50.0
        )
        sales_last_30_days = st.number_input(
            "Sales in Last 30 Days", min_value=0.0, value=300.0
        )

    with col2:
        stock_turnover_ratio = st.number_input(
            "Stock Turnover Ratio", min_value=0.0, value=3.0
        )
        forecast_error = st.number_input(
            "Forecast Error", value=0.0
        )
        season = st.selectbox(
            "Season", ["peak", "off-peak"]
        )
        item_category = st.selectbox(
            "Item Category", ["essential", "non-essential"]
        )
        supplier_reliability = st.selectbox(
            "Supplier Reliability", ["high", "low"]
        )

    submitted = st.form_submit_button(
        "Predict Stock Risk",
        use_container_width=True
    )

if submitted:
    input_data = pd.DataFrame([{
        "current_stock": current_stock,
        "avg_daily_demand": avg_daily_demand,
        "lead_time_days": lead_time_days,
        "reorder_point": reorder_point,
        "sales_last_30_days": sales_last_30_days,
        "stock_turnover_ratio": stock_turnover_ratio,
        "forecast_error": forecast_error,
        "season": season,
        "item_category": item_category,
        "supplier_reliability": supplier_reliability
    }])

    try:
        prediction = int(model.predict(input_data)[0])

        if prediction == 1:
            st.error("Prediction: STOCKOUT")
            st.write(
                "The model predicts a risk of insufficient inventory."
            )
        else:
            st.success("Prediction: OVERSTOCK")
            st.write(
                "The model predicts a risk of excess inventory."
            )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = model.named_steps["classifier"].classes_

            st.subheader("Prediction Probabilities")

            for class_value, probability in zip(classes, probabilities):
                label = (
                    "Stockout" if int(class_value) == 1
                    else "Overstock"
                )
                st.write(f"{label}: {probability:.2%}")
                st.progress(float(probability))

        st.caption(
            "Predictions are estimates from the trained model, "
            "not guarantees of actual inventory outcomes."
        )

        with st.expander("View input data"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.info(
            "Check that the model was trained with the same "
            "10 input columns and compatible preprocessing."
        )

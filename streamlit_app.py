from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")


@st.cache_resource
def load_model():
    """Load the trained house price model."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered",
)

st.title("House Price Prediction System")
st.caption("Enter the property details to estimate its market price.")

model = load_model()

with st.form("house_details", border=True):
    st.subheader("House details")
    area = st.number_input(
        "House area (sq. ft.)",
        min_value=600,
        max_value=3000,
        value=1500,
        step=50,
    )
    bedrooms = st.number_input(
        "Number of bedrooms",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
    )
    age = st.number_input(
        "House age (years)",
        min_value=1,
        max_value=29,
        value=10,
        step=1,
    )
    submitted = st.form_submit_button(
        "Predict House Price",
        type="primary",
        use_container_width=True,
    )

if submitted:
    features = pd.DataFrame(
        [[area, bedrooms, age]],
        columns=["area", "bedrooms", "age"],
    )
    predicted_price = float(model.predict(features)[0])
    st.metric("Estimated House Price", f"${predicted_price:,.2f}")

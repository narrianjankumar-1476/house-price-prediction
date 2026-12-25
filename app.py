import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

@st.cache_resource
def load_model():
    return joblib.load("house_model (2).pkl")

artifact = load_model()
model = artifact["model"]
neighborhoods = artifact["neighborhoods"]

st.title("🏠 House Price Predictor")
st.write("Enter house details to predict the price in Indian rupees.")

usd_to_inr = st.number_input(
    "USD to INR exchange rate",
    min_value=1.0,
    value=85.0,
    step=0.1
)

col1, col2 = st.columns(2)

with col1:
    quality = st.slider("Overall quality", 1, 10, 6)
    area = st.number_input("Living area (sq ft)", 400, 4000, 1500, step=50)
    basement = st.number_input("Basement area (sq ft)", 0, 3000, 800, step=50)
    lot = st.number_input("Lot area (sq ft)", 1000, 50000, 9000, step=500)

with col2:
    garage = st.selectbox("Garage capacity", [0, 1, 2, 3, 4], index=2)
    bath = st.selectbox("Full bathrooms", [0, 1, 2, 3, 4], index=2)
    year = st.number_input("Year built", 1872, 2010, 1990)
    neighborhood = st.selectbox("Neighborhood", neighborhoods)

if st.button("Predict price"):
    row = pd.DataFrame([{
        "OverallQual": quality,
        "GrLivArea": area,
        "TotalBsmtSF": basement,
        "GarageCars": garage,
        "FullBath": bath,
        "YearBuilt": year,
        "LotArea": lot,
        "Neighborhood": neighborhood
    }])

    price_usd = np.expm1(model.predict(row)[0])
    price_inr = price_usd * usd_to_inr

    st.success(f"Estimated price: ₹{price_inr:,.2f}")

import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")


@st.cache_resource
def load_model():
    return joblib.load("house_model (1).pkl")


artifact = load_model()
model = artifact["model"]
neighborhoods = artifact["neighborhoods"]

st.title("🏠 House Price Predictor")
st.write("Enter the house details to get an estimated sale price. "
         "The model is trained on the Ames, Iowa housing dataset (prices in USD).")

col1, col2 = st.columns(2)
with col1:
    quality = st.slider("Overall quality (1 = poor, 10 = excellent)", 1, 10, 6)
    area = st.number_input("Living area (sq ft)", 400, 4000, 1500, step=50)
    basement = st.number_input("Basement area (sq ft)", 0, 3000, 800, step=50)
    lot = st.number_input("Lot area (sq ft)", 1000, 50000, 9000, step=500)
with col2:
    garage = st.selectbox("Garage capacity (cars)", [0, 1, 2, 3, 4], index=2)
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
        "Neighborhood": neighborhood,
    }])
    price = np.expm1(model.predict(row)[0])
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated price: ₹{prediction:,.2f}")
    st.caption("This is an estimate from a machine learning model, not a professional valuation.")

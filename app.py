usd_to_inr = st.number_input(
    "USD to INR exchange rate",
    min_value=1.0,
    value=85.0,
    step=0.1
)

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

    price_usd = np.expm1(model.predict(row)[0])
    price_inr = price_usd * usd_to_inr

    st.success(f"Estimated price: ₹{price_inr:,.2f}")

    st.caption("Estimated using the Ames, Iowa housing model.")

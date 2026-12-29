import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("model.joblib")

st.title("House Price Predictor")
st.write("Enter the house details and click Predict.")

values = {}
for column in saved["columns"]:
    label = column.replace("_", " ").title()
    if column in saved["numbers"]:
        values[column] = st.number_input(label, min_value=0.0, value=saved["numbers"][column])
    else:
        values[column] = st.selectbox(label, saved["categories"][column])

if st.button("Predict"):
    price = saved["model"].predict(pd.DataFrame([values]))[0]
    st.success(f"Predicted price: {price:,.0f}")

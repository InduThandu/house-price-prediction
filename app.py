import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

st.title("🏠 House Price Prediction")
st.write("Enter house details to predict the estimated price.")

model = joblib.load("models/house_price_model.pkl")

data = pd.read_csv("dataset/houseprice_data.csv")

target_candidates = [
    "price",
    "Price",
    "house_price",
    "HousePrice",
    "house price",
    "SalePrice",
    "selling_price",
    "SellingPrice"
]

target = None

for column in target_candidates:
    if column in data.columns:
        target = column
        break

if target is None:
    st.error("Price column not found in dataset.")
    st.stop()

features = data.drop(columns=[target])

user_data = {}

for column in features.columns:

    if pd.api.types.is_numeric_dtype(features[column]):

        default_value = float(features[column].median())

        user_data[column] = st.number_input(
            column,
            value=default_value
        )

    else:

        options = features[column].dropna().unique().tolist()

        if len(options) > 0:
            user_data[column] = st.selectbox(
                column,
                options
            )
        else:
            user_data[column] = ""

input_data = pd.DataFrame([user_data])

if st.button("Predict House Price"):

    prediction = model.predict(input_data)

    st.success(
        f"Estimated House Price: {prediction[0]:,.2f}"
    )
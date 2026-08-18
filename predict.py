import pandas as pd
import joblib

model = joblib.load("models/house_price_model.pkl")

data = pd.read_csv("dataset/house_data.csv")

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
    raise ValueError("Target column not found.")

features = data.drop(columns=[target])

sample = features.iloc[[0]]

prediction = model.predict(sample)

print("Predicted House Price:", prediction[0])
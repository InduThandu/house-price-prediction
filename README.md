# House Price Prediction Using Machine Learning

## Project Description

This project predicts house prices using machine learning techniques.

The system takes house-related features such as area, number of bedrooms, location, and other available property features and predicts the estimated house price.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Machine Learning Algorithm

Random Forest Regressor

## Machine Learning Type

Supervised Learning - Regression

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure

house-price-prediction/

├── dataset/

├── notebooks/

├── src/

├── models/

├── app.py

├── requirements.txt

└── README.md

## How to Run

Install dependencies:

pip install -r requirements.txt

Train the model:

python src/train.py

Run the web application:

streamlit run app.py
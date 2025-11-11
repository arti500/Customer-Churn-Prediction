import streamlit as st
import joblib
import numpy as np

# Load Model and Feature Columns
model = joblib.load("models/churn_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.title("📊 Customer Churn Prediction System")
st.write("Enter customer details to predict whether they will leave the service or stay.")

# Input fields
tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=500.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
contract_one_year = 1 if contract == "One year" else 0
contract_two_year = 1 if contract == "Two year" else 0

# Prepare input vector
input_vector = np.zeros(len(feature_columns))

# Assign input values to their correct feature positions
input_vector[feature_columns.index("tenure")] = tenure
input_vector[feature_columns.index("MonthlyCharges")] = monthly_charges
input_vector[feature_columns.index("TotalCharges")] = total_charges

if "Contract_One year" in feature_columns:
    input_vector[feature_columns.index("Contract_One year")] = contract_one_year

if "Contract_Two year" in feature_columns:
    input_vector[feature_columns.index("Contract_Two year")] = contract_two_year

# Prediction
prediction = model.predict([input_vector])[0]
probability = model.predict_proba([input_vector])[0][1]

if prediction == 1:
    st.error(f"⚠️ Customer is LIKELY to Churn. Probability: {probability:.2f}")
else:
    st.success(f"✅ Customer is NOT likely to Churn. Probability: {probability:.2f}")

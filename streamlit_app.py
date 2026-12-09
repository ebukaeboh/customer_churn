import streamlit as st
import pandas as pd
import joblib

model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

st.title("Customer Churn Prediction")
st.write("Enter customer details to predict if they will leave.")

tenure = st.slider("Tenure (months), 0, 72, 12")
contract = st.selectbox("Contact Type", ["Month-to-month", "One year", "Two year"])
monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)

if st.button("Predict"):
    data = {col: 0 for col in model_columns}
    data['tenure'] = tenure
    data['Monthly Charges'] = monthly
    data['TotalCharges'] = tenure * monthly
    if contract == "One year":
        if 'Contract_One year' in data:
            data['Contract_One year'] = 1
    if contract == "Two year":
        if 'contract_Two year' in data:
            data['Contract_Two year'] = 1
    input_df = pd.DataFrame([data])[model_columns]
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]
    churn_index = list(model.classes_).index('Yes')
    churn_prob = proba[churn_index] * 100
    st.write(f"Churn ProbabilityP: {churn_prob:.1f}%")
    if prediction == 'Yes':
        st.error(f"Likely to LEAVE - {churn_prob:.1f}% chance of churn")
    else:
        st.success(f"Likely to STAY - {100 - churn_prob:.1f}% chance of staying")
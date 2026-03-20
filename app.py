import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

st.title("💰 Salary Predictor")
st.write("Predict salary based on age")

# Input
age = st.slider("Select Age", 18, 60, 25)

# Prediction
if st.button("Predict Salary"):
    prediction = model.predict(np.array([[age]]))
    st.success(f"Estimated Salary: ₹{int(prediction[0]):,}")
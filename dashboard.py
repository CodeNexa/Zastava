
import streamlit as st
import pandas as pd
import joblib

st.title("Predictive Maintenance Dashboard")

clf_model = joblib.load("../models/rf_model.joblib")
reg_model = joblib.load("../models/rf_regressor.joblib")

st.sidebar.header("Input Parameters")
temperature = st.sidebar.slider("Temperature", 50, 100, 75)
vibration = st.sidebar.slider("Vibration", 0, 1, 0.5)
pressure = st.sidebar.slider("Pressure", 10, 50, 30)

if st.sidebar.button("Predict"):
    X = pd.DataFrame([[temperature, vibration, pressure]],
                     columns=["temperature","vibration","pressure"])
    failure = clf_model.predict(X)[0]
    forecast_temp = reg_model.predict(X)[0]
    st.write(f"Failure Prediction: {'Yes' if failure==1 else 'No'}")
    st.write(f"Forecasted Temperature: {forecast_temp:.2f}")

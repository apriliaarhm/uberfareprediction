import streamlit as st
import numpy as np
import joblib
import gdown
import os

# Link Google Drive
model_url = "https://drive.google.com/uc?id=1OncDplzuQCuefAoF9eKENZwdzu3bxXUv"
scaler_url = "https://drive.google.com/uc?id=1k4o5mjJDtEam-_cafU7wCQaQlC7JN8RC"

# Download model jika belum ada
if not os.path.exists("model.pkl"):
    gdown.download(model_url, "model.pkl", quiet=False)
if not os.path.exists("scaler.pkl"):
    gdown.download(scaler_url, "scaler.pkl", quiet=False)

# Load model & scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Prediksi Tarif Uber 🚖")

pickup_longitude = st.number_input("Pickup Longitude", value=-73.985428)
pickup_latitude = st.number_input("Pickup Latitude", value=40.748817)
dropoff_longitude = st.number_input("Dropoff Longitude", value=-73.985428)
dropoff_latitude = st.number_input("Dropoff Latitude", value=40.748817)
passenger_count = st.number_input("Passenger Count", min_value=1, max_value=6, value=1)
pickup_hour = st.number_input("Pickup Hour (0-23)", min_value=0, max_value=23, value=12)
pickup_day = st.number_input("Pickup Day (0=Senin, 6=Minggu)", min_value=0, max_value=6, value=3)

if st.button("Prediksi Tarif"):
    X_new = np.array([[pickup_longitude, pickup_latitude, dropoff_longitude,
                       dropoff_latitude, passenger_count, pickup_hour, pickup_day]])
    X_new_scaled = scaler.transform(X_new)
    fare_pred = model.predict(X_new_scaled)[0]
    st.success(f"Estimasi tarif perjalanan: ${fare_pred:.2f}")

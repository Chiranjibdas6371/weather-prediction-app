import streamlit as st
import pandas as pd 
import numpy as np
from tensorflow.keras.models import load_model
import joblib
model = load_model(r"C:\Users\chira\OneDrive\Desktop\All_projects\weather_prediction\best_weather_lstm (1).h5",compile=False)
scaler = joblib.load("scaler_multi.pkl")
st.title("☁️ next day tempreature prediction ")
uploader=st.file_uploader("please upload a CSV file..",type=['csv'])
if uploader is not None:
    new_df = pd.read_csv(uploader)  

    new_df = new_df[[
        "Temperature (C)",
        "Apparent Temperature (C)",
        "Humidity",
        "Wind Speed (km/h)",
        "Wind Bearing (degrees)",
        "Visibility (km)",
        "Pressure (millibars)"
    ]]
    st.subheader("Uploaded Data Preview")
    st.dataframe(new_df.head())

    scaled_new = scaler.transform(new_df)
    X_test = []
    if len(scaled_new) >= 30:
         X_test.append(scaled_new[-30:])
    X_test = np.array(X_test)
    
    y_pred_scaled = model.predict(X_test)

    y_pred = scaler.inverse_transform(
        np.concatenate([y_pred_scaled, np.zeros((y_pred_scaled.shape[0], scaled_new.shape[1]-1))], axis=1)
    )[:,0]
    st.subheader("📈 Predicted Temperature for Next Day")
    st.success(f"{y_pred[0]:.2f} °C")




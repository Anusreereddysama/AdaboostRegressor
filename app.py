import streamlit as st
import numpy as np
import pandas as pd
import os
import joblib

from sklearn.ensemble import AdaBoostRegressor

# Create models folder
os.makedirs("models", exist_ok=True)

MODEL_PATH = "models/adaboost_regressor.pkl"

# Train model automatically if model missing
if not os.path.exists(MODEL_PATH):

    df = pd.read_csv("data/processed/cleaned_housing.csv")

    X = df.drop("MedInc", axis=1)

    y = df["MedInc"]

    model = AdaBoostRegressor(
        n_estimators=20,
        learning_rate=1.0,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

else:
    model = joblib.load(MODEL_PATH)

# Streamlit UI
st.title("California Housing AdaBoost Regressor")

st.write("Predict Median Income")

# Inputs
house_age = st.number_input("House Age")

ave_rooms = st.number_input("Average Rooms")

ave_bedrooms = st.number_input("Average Bedrooms")

population = st.number_input("Population")

ave_occup = st.number_input("Average Occupancy")

latitude = st.number_input("Latitude")

longitude = st.number_input("Longitude")

# Predict
if st.button("Predict Median Income"):

    input_data = np.array([[ 
        house_age,
        ave_rooms,
        ave_bedrooms,
        population,
        ave_occup,
        latitude,
        longitude
    ]])

    prediction = model.predict(input_data)

    st.success(f"Predicted Median Income: {prediction[0]:.2f}")
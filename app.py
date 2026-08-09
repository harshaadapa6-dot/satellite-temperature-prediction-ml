
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/best_temperature_model.pkl"
FEATURES_PATH = "models/feature_names.pkl"

st.set_page_config(page_title="Satellite Thermal Predictor", page_icon="🛰️", layout="centered")

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

st.title("🛰️ Satellite Thermal Temperature Predictor")
st.write(
    "Predict a simulated spacecraft component temperature from telemetry and "
    "thermal-environment parameters using machine learning."
)

st.info(
    "Dataset note: the included telemetry dataset is synthetic and physically-inspired "
    "for an academic prototype. It is not NASA flight engineering telemetry."
)

solar_flux = st.number_input("Solar flux (W/m²)", 900.0, 1600.0, 1361.0)
eclipse_flag = st.selectbox("Eclipse state", [0, 1], format_func=lambda x: "Sunlight" if x == 0 else "Eclipse")
sun_angle = st.number_input("Sun angle (degrees)", 0.0, 100.0, 50.0)
altitude = st.number_input("Altitude (km)", 450.0, 550.0, 500.0)
battery_voltage = st.number_input("Battery voltage (V)", 25.0, 31.0, 28.2)
panel_power = st.number_input("Solar panel power (W)", 0.0, 1000.0, 700.0)
internal_power = st.number_input("Internal power (W)", 250.0, 600.0, 420.0)
radiator_temp = st.number_input("Radiator temperature (°C)", -20.0, 40.0, 10.0)

if st.button("Predict Temperature", type="primary"):
    values = {
        "solar_flux_w_m2": solar_flux,
        "eclipse_flag": eclipse_flag,
        "sun_angle_deg": sun_angle,
        "altitude_km": altitude,
        "battery_voltage_v": battery_voltage,
        "solar_panel_power_w": panel_power,
        "internal_power_w": internal_power,
        "radiator_temp_c": radiator_temp,
    }
    X = pd.DataFrame([[values[f] for f in features]], columns=features)
    prediction = float(model.predict(X)[0])

    st.success(f"Predicted component temperature: {prediction:.2f} °C")

    if prediction >= 60:
        st.warning("High-temperature region: investigate thermal conditions.")
    elif prediction >= 45:
        st.warning("Elevated temperature region.")
    else:
        st.success("Temperature is within the prototype's nominal range.")

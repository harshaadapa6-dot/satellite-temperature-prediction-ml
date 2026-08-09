
# 🛰️ Satellite Thermal Temperature Prediction Using Machine Learning

## 1. Project idea

This project predicts the temperature of a **simulated spacecraft component** from telemetry and thermal-environment parameters.

The ML task is **supervised regression**.

### Inputs
- Solar flux
- Eclipse state
- Sun angle
- Orbital altitude
- Battery voltage
- Solar-panel power
- Internal power consumption
- Radiator temperature

### Output
- Predicted component temperature in °C

> Important: the included dataset is **synthetic and physically-inspired**. It is intended for a 2-day academic ML prototype and should not be presented as real NASA spacecraft engineering telemetry.

## 2. Project pipeline

Dataset → Cleaning → EDA → Time-aware train/test split → Regression models → Evaluation → Best model → Streamlit UI

## 3. Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Metrics:
- MAE
- RMSE
- R²

## 4. Folder structure

```text
satellite_temperature_prediction/
├── app.py
├── requirements.txt
├── data/
│   └── satellite_thermal_telemetry.csv
├── models/
├── outputs/
├── src/
│   ├── eda.py
│   ├── predict.py
│   └── train_model.py
└── notebooks/
```

## 5. Setup

Recommended Python: 3.11–3.13.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install:

```bash
pip install -r requirements.txt
```

## 6. Run EDA

```bash
python src/eda.py
```

## 7. Train models

```bash
python src/train_model.py
```

This creates:

```text
models/best_temperature_model.pkl
models/model_results.csv
models/feature_names.pkl
```

## 8. Start the web app

```bash
streamlit run app.py
```

## 9. Dataset

The CSV contains 6,000 timestamped synthetic telemetry observations.

The target is:

```text
component_temperature_c
```

## 10. Space-tech grounding

The project is inspired by spacecraft thermal/telemetry monitoring. Public NASA archives contain satellite/instrument temperature and telemetry-related datasets, but actual spacecraft engineering telemetry is not always packaged as a simple CSV suitable for a two-day student project.

Useful NASA sources for future extensions:

- NASA Open Data / TEMPEST STP-H8 temperature and sensor telemetry
- NASA SMAP telemetry-related datasets
- NASA/SMAP spacecraft anomaly-detection research

Do not claim the synthetic CSV is collected from NASA.

## 11. Possible future improvements

- Replace synthetic data with a real spacecraft telemetry dataset.
- Add time-series lag features.
- Predict temperature 10–60 minutes ahead.
- Add anomaly detection.
- Add thermal safety alerts.
- Deploy the Streamlit app.
- Compare Random Forest with XGBoost/Gradient Boosting.
- Use LSTM/Temporal CNN for a more advanced version.

## 12. Suggested project title for college

**Machine Learning-Based Satellite Thermal Temperature Prediction System**

Alternative:

**AI-Assisted Spacecraft Thermal Monitoring and Temperature Prediction**

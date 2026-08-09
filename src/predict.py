
import joblib
import pandas as pd

MODEL_PATH = "models/best_temperature_model.pkl"
FEATURES_PATH = "models/feature_names.pkl"

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

def predict_temperature(values: dict) -> float:
    X = pd.DataFrame([[values[f] for f in features]], columns=features)
    return float(model.predict(X)[0])

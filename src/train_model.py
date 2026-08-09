
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "data/satellite_thermal_telemetry.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").dropna()

features = [
    "solar_flux_w_m2",
    "eclipse_flag",
    "sun_angle_deg",
    "altitude_km",
    "battery_voltage_v",
    "solar_panel_power_w",
    "internal_power_w",
    "radiator_temp_c",
]
target = "component_temperature_c"

# Time-aware split: first 80% for training, last 20% for testing.
split = int(len(df) * 0.8)
X_train, X_test = df[features].iloc[:split], df[features].iloc[split:]
y_train, y_test = df[target].iloc[:split], df[target].iloc[split:]

models = {
    "linear_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "decision_tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "random_forest": RandomForestRegressor(
        n_estimators=250, max_depth=16, random_state=42, n_jobs=-1
    ),
}

results = []
best_name = None
best_model = None
best_rmse = float("inf")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    r2 = r2_score(y_test, pred)

    results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    if rmse < best_rmse:
        best_rmse = rmse
        best_name = name
        best_model = model

results_df = pd.DataFrame(results).sort_values("RMSE")
print(results_df.to_string(index=False))

joblib.dump(best_model, f"{MODEL_DIR}/best_temperature_model.pkl")
results_df.to_csv(f"{MODEL_DIR}/model_results.csv", index=False)

# Save feature names for the app.
joblib.dump(features, f"{MODEL_DIR}/feature_names.pkl")

print(f"\nBest model: {best_name}")
print(f"Saved: {MODEL_DIR}/best_temperature_model.pkl")

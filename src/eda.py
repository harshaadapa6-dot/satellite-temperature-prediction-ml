
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/satellite_thermal_telemetry.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

plt.figure(figsize=(11, 5))
plt.plot(df["timestamp"], df["component_temperature_c"])
plt.title("Simulated Satellite Component Temperature Over Time")
plt.xlabel("Time")
plt.ylabel("Temperature (°C)")
plt.tight_layout()
plt.savefig("outputs/temperature_over_time.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df.drop(columns=["timestamp"]).corr(), cmap="coolwarm", center=0)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.scatter(df["solar_panel_power_w"], df["component_temperature_c"], alpha=0.25)
plt.title("Solar Panel Power vs Component Temperature")
plt.xlabel("Solar Panel Power (W)")
plt.ylabel("Component Temperature (°C)")
plt.tight_layout()
plt.savefig("outputs/panel_power_vs_temperature.png", dpi=150)
plt.close()

print("EDA plots saved in outputs/")

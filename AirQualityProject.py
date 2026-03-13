# |=========================================|
# | AIR QUALITY PREDICTION AND ALERT SYSTEM |
# |=========================================|

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

CSV_PATH        = r"C:\Users\Hariom\Documents\Air_Quality_Project\openaq_location_8118_measurments.csv"
TARGET_PARAMETER = "pm25"   # change to 'pm10', 'o3', 'no2' etc. if needed


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("CSV file not found. Check CSV_PATH.")

df = pd.read_csv(CSV_PATH)

print("Dataset loaded")
print("Columns:", df.columns.tolist())


# ─────────────────────────────────────────────────────────────────────────────
# 2. AUTO-DETECT DATE COLUMN
# ─────────────────────────────────────────────────────────────────────────────

date_col = None
for col in ["date.utc", "date.local", "date", "datetime", "time", "timestamp"]:
    if col in df.columns:
        date_col = col
        break

if date_col is None:
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            date_col = col
            break

if date_col:
    df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FILTER TO TARGET POLLUTANT AND DETECT VALUE COLUMN
# ─────────────────────────────────────────────────────────────────────────────

if "parameter" in df.columns:
    available_params = df["parameter"].unique().tolist()
    print("Parameters in dataset:", available_params)

    if TARGET_PARAMETER in available_params:
        df = df[df["parameter"] == TARGET_PARAMETER].copy()
        print(f"Filtered to '{TARGET_PARAMETER}' — {len(df)} rows remaining")
    else:
        print(f"WARNING: '{TARGET_PARAMETER}' not found. Available: {available_params}")
        print("Proceeding without parameter filter — results may be unreliable.")

pollution_col = None

for col in df.columns:
    if "pm25" in col.lower() or "pm2.5" in col.lower():
        pollution_col = col
        break

if pollution_col is None and "value" in df.columns:
    pollution_col = "value"

if pollution_col is None:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        raise ValueError("No numeric pollution column found.")
    pollution_col = numeric_cols[0]

print("Using pollution column:", pollution_col)


# ─────────────────────────────────────────────────────────────────────────────
# 4. CLEAN DATA
# ─────────────────────────────────────────────────────────────────────────────

if date_col:
    df = df[[date_col, pollution_col]]
    df.columns = ["date", "pm25"]
    df = df.dropna().sort_values("date")
    df = df.groupby("date")["pm25"].mean().reset_index()
else:
    df = df[[pollution_col]]
    df.columns = ["pm25"]
    df = df.dropna()
    df["date"] = range(len(df))

df = df[(df["pm25"] >= 0) & (df["pm25"] <= 1000)]

print(f"Clean rows : {len(df)}")
print(f"PM2.5 range: {df['pm25'].min():.1f} – {df['pm25'].max():.1f} µg/m³")


# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

df["lag1"]         = df["pm25"].shift(1)
df["lag2"]         = df["pm25"].shift(2)
df["lag3"]         = df["pm25"].shift(3)
df["rolling3"]     = df["pm25"].rolling(3).mean()
df["rolling_std3"] = df["pm25"].rolling(3).std()

df = df.dropna()

X = df[["lag1", "lag2", "lag3", "rolling3", "rolling_std3"]]
y = df["pm25"]


# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAIN / TEST SPLIT  (temporal — no random shuffle)
# ─────────────────────────────────────────────────────────────────────────────

split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")


# ─────────────────────────────────────────────────────────────────────────────
# 7. TRAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# ─────────────────────────────────────────────────────────────────────────────
# 8. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

preds = model.predict(X_test)
mae   = mean_absolute_error(y_test, preds)
rmse  = np.sqrt(mean_squared_error(y_test, preds))
r2    = r2_score(y_test, preds)

print("\n--- Model Performance ---")
print(f"MAE  : {mae:.2f} µg/m³")
print(f"RMSE : {rmse:.2f} µg/m³")
print(f"R²   : {r2:.3f}")

importances = pd.Series(model.feature_importances_, index=X.columns)
print("\n--- Feature Importances ---")
print(importances.sort_values(ascending=False).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 9. PREDICT NEXT VALUE
# ─────────────────────────────────────────────────────────────────────────────

latest = df.iloc[-1]

next_input = pd.DataFrame({
    "lag1":         [latest["pm25"]],
    "lag2":         [latest["lag1"]],
    "lag3":         [latest["lag2"]],
    "rolling3":     [df["pm25"].tail(3).mean()],
    "rolling_std3": [df["pm25"].tail(3).std()]
})

prediction = max(0.0, model.predict(next_input)[0])

print(f"\nPredicted next PM2.5: {round(prediction, 2)} µg/m³")


# ─────────────────────────────────────────────────────────────────────────────
# 10. CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def classify(pm):
    """Classify PM2.5 (µg/m³) using US EPA AQI concentration breakpoints."""
    pm = round(pm, 1)
    if pm < 0:       return "Invalid"
    elif pm <= 12.0: return "Good"
    elif pm <= 35.4: return "Moderate"
    elif pm <= 55.4: return "Unhealthy for Sensitive Groups"
    elif pm <= 150.4: return "Unhealthy"
    elif pm <= 250.4: return "Very Unhealthy"
    else:            return "Hazardous"


def pm25_to_aqi(pm):
    """Convert PM2.5 µg/m³ to AQI number (0–500) via EPA linear interpolation."""
    breakpoints = [
        (0.0,   12.0,   0,   50),
        (12.1,  35.4,   51,  100),
        (35.5,  55.4,   101, 150),
        (55.5,  150.4,  151, 200),
        (150.5, 250.4,  201, 300),
        (250.5, 350.4,  301, 400),
        (350.5, 500.4,  401, 500),
    ]
    pm = round(pm, 1)
    for c_lo, c_hi, aqi_lo, aqi_hi in breakpoints:
        if c_lo <= pm <= c_hi:
            return round(((aqi_hi - aqi_lo) / (c_hi - c_lo)) * (pm - c_lo) + aqi_lo)
    return 500


aqi_number = pm25_to_aqi(prediction)

print(f"Air Quality Level : {classify(prediction)}")
print(f"AQI Number        : {aqi_number}")

if aqi_number > 150:
    print("ALERT: Air quality is Unhealthy. Avoid prolonged outdoor activity.")
elif aqi_number > 100:
    print("CAUTION: Sensitive groups should limit outdoor exertion.")
else:
    print("Air quality is acceptable.")


# ─────────────────────────────────────────────────────────────────────────────
# 11. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Air Quality Prediction Dashboard", fontsize=14, fontweight="bold")

# PM2.5 trend
ax = axes[0, 0]
ax.plot(df["date"], df["pm25"], linewidth=0.8, color="#2196F3", alpha=0.8)
ax.set_title("PM2.5 Trend (full history)")
ax.set_xlabel("Time")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.axhline(12.0, color="green",  linestyle="--", linewidth=0.8, label="Good / Moderate (12.0)")
ax.axhline(35.4, color="orange", linestyle="--", linewidth=0.8, label="Moderate / USG (35.4)")
ax.axhline(55.4, color="red",    linestyle="--", linewidth=0.8, label="USG / Unhealthy (55.4)")
ax.legend(fontsize=7)
ax.tick_params(axis="x", rotation=30)

# Actual vs Predicted
ax = axes[0, 1]
ax.plot(range(len(y_test)), y_test.values, label="Actual",    color="#2196F3", linewidth=1)
ax.plot(range(len(preds)),  preds,          label="Predicted", color="#FF5722", linewidth=1, linestyle="--")
ax.set_title(f"Actual vs Predicted (test set)\nMAE={mae:.2f}  R²={r2:.3f}")
ax.set_xlabel("Test sample index")
ax.set_ylabel("PM2.5 (µg/m³)")
ax.legend()

# Error distribution
ax = axes[1, 0]
errors = y_test.values - preds
ax.hist(errors, bins=30, color="#9C27B0", edgecolor="white", linewidth=0.5)
ax.axvline(0, color="black", linewidth=1, linestyle="--")
ax.set_title("Prediction Error Distribution")
ax.set_xlabel("Error  (Actual − Predicted)  µg/m³")
ax.set_ylabel("Count")

# Feature importances
ax = axes[1, 1]
imp_sorted = importances.sort_values()
ax.barh(imp_sorted.index, imp_sorted.values, color="#4CAF50")
ax.set_title("Feature Importances")
ax.set_xlabel("Importance score")

plt.tight_layout()
plt.savefig("air_quality_dashboard.png", dpi=150, bbox_inches="tight")
print("\nDashboard saved → air_quality_dashboard.png")
plt.show()
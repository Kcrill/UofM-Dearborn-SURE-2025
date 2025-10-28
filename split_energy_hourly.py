import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import mean_absolute_error

# ==========================
# STEP 1: Load and preprocess
# ==========================
df = pd.read_excel("session_data.xlsx")

# Ensure datetime format
df['Arrival'] = pd.to_datetime(df['Arrival'])
df['Departure'] = pd.to_datetime(df['Departure'])

# Prepare a list to collect expanded records
expanded = []

for _, row in df.iterrows():
    start = row['Arrival']
    end = row['Departure']
    wh = row['Energy_(Wh)']

    duration_hours = (end - start).total_seconds() / 3600
    if duration_hours == 0:
        continue  # skip if duration is zero

    wh_per_hour = wh / duration_hours

    # Round down start to the hour
    current = start.replace(minute=0, second=0, microsecond=0)

    while current < end:
        hour_end = current + pd.Timedelta(hours=1)

        # Get overlapping time
        overlap_start = max(start, current)
        overlap_end = min(end, hour_end)
        overlap_hours = (overlap_end - overlap_start).total_seconds() / 3600

        energy = wh_per_hour * overlap_hours

        expanded.append({
            'datetime': current,
            'Wh': energy
        })

        current = hour_end

# Convert expanded list to DataFrame
result = pd.DataFrame(expanded)

# Add date and hour columns
result['date'] = result['datetime'].dt.date
result['hour'] = result['datetime'].dt.hour

# Group by datetime (hourly)
hourly = result.groupby('datetime')['Wh'].sum().reset_index()

# Group by date (daily)
daily = result.groupby('date')['Wh'].sum().reset_index()

# Save to Excel
with pd.ExcelWriter("output_wh_summary.xlsx") as writer:
    hourly.to_excel(writer, sheet_name="Hourly Summary", index=False)
    daily.to_excel(writer, sheet_name="Daily Summary", index=False)

print("✅ Output saved to 'output_wh_summary.xlsx'")

# ==========================
# STEP 2: Prepare features
# ==========================
# --- Hourly ---
hourly['hour'] = hourly['datetime'].dt.hour
hourly['dayofweek'] = hourly['datetime'].dt.dayofweek
X_hourly = hourly[['hour', 'dayofweek']]
y_hourly = hourly['Wh']

# --- Daily ---
daily['date'] = pd.to_datetime(daily['date'])
daily['dayofweek'] = daily['date'].dt.dayofweek
X_daily = daily[['dayofweek']]
y_daily = daily['Wh']

# ==========================
# STEP 3: Learning Curves (cross-validation only)
# ==========================
def plot_learning_curve(model, X, y, title):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y,
        cv=5,
        scoring='neg_mean_absolute_error',
        train_sizes=np.linspace(0.1, 1.0, 10),
        n_jobs=-1
    )

    # Only use cross-validation (test) error
    test_errors = -np.mean(test_scores, axis=1)

    plt.figure(figsize=(8,6))
    plt.plot(train_sizes, test_errors, 'o-', label="Cross-validation error")
    plt.xlabel("Training Set Size")
    plt.ylabel("Mean Absolute Error (Wh)")
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

# Plot curves for both models
plot_learning_curve(XGBRegressor(n_estimators=100, random_state=42), X_hourly, y_hourly, "Learning Curve - Hourly Model (XGBoost)")
plot_learning_curve(XGBRegressor(n_estimators=100, random_state=42), X_daily, y_daily, "Learning Curve - Daily Model (XGBoost)")

# ==========================
# STEP 4: Train final models and test accuracy
# ==========================
# Hourly model
Xh_train, Xh_test, yh_train, yh_test = train_test_split(X_hourly, y_hourly, test_size=0.2, random_state=42)
final_hourly = XGBRegressor(n_estimators=100, random_state=42).fit(Xh_train, yh_train)
hourly_preds = final_hourly.predict(Xh_test)
print(f"Hourly MAE: {mean_absolute_error(yh_test, hourly_preds):.2f} Wh")

# Daily model
Xd_train, Xd_test, yd_train, yd_test = train_test_split(X_daily, y_daily, test_size=0.2, random_state=42)
final_daily = XGBRegressor(n_estimators=100, random_state=42).fit(Xd_train, yd_train)
daily_preds = final_daily.predict(Xd_test)
print(f"Daily MAE: {mean_absolute_error(yd_test, daily_preds):.2f} Wh")

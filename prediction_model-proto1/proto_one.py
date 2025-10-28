import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# --- 1. Load Excel Data ---
file_path = 'output_wh_summary.xlsx'  # Replace with your actual filename

hourly_df = pd.read_excel(file_path, sheet_name='Hourly Summary')
daily_df = pd.read_excel(file_path, sheet_name='Daily Summary')

# --- 2. Preprocess Hourly Data ---
hourly_df['datetime'] = pd.to_datetime(hourly_df['datetime'])
hourly_df['Hour'] = hourly_df['datetime'].dt.hour
hourly_df['Day'] = hourly_df['datetime'].dt.day
hourly_df['Weekday'] = hourly_df['datetime'].dt.weekday
hourly_df['Month'] = hourly_df['datetime'].dt.month

# --- 3. Preprocess Daily Data ---
daily_df['date'] = pd.to_datetime(daily_df['date'])
daily_df['Day'] = daily_df['date'].dt.day
daily_df['Weekday'] = daily_df['date'].dt.weekday
daily_df['Month'] = daily_df['date'].dt.month

# --- 4. Train Hourly Model ---
X_hourly = hourly_df[['Hour', 'Day', 'Weekday', 'Month']]
y_hourly = hourly_df['Wh']

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_hourly, y_hourly, test_size=0.2, random_state=42)

model_hourly = XGBRegressor()
model_hourly.fit(X_train_h, y_train_h)

y_pred_h = model_hourly.predict(X_test_h)
print("Hourly MAE:", mean_absolute_error(y_test_h, y_pred_h))

# --- 5. Train Daily Model ---
X_daily = daily_df[['Day', 'Weekday', 'Month']]
y_daily = daily_df['Wh']

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_daily, y_daily, test_size=0.2, random_state=42)

model_daily = XGBRegressor()
model_daily.fit(X_train_d, y_train_d)

y_pred_d = model_daily.predict(X_test_d)
print("Daily MAE:", mean_absolute_error(y_test_d, y_pred_d))

# --- 6. Predict Next 24 Hours ---
future_hours = []
last_time = hourly_df['datetime'].max()

for i in range(1, 25):
    future_time = last_time + timedelta(hours=i)
    future_hours.append({
        'Hour': future_time.hour,
        'Day': future_time.day,
        'Weekday': future_time.weekday(),
        'Month': future_time.month
    })

future_hour_df = pd.DataFrame(future_hours)
hourly_predictions = model_hourly.predict(future_hour_df)

# --- 7. Predict Next 7 Days ---
future_days = []
last_date = daily_df['date'].max()

for i in range(1, 8):
    future_date = last_date + timedelta(days=i)
    future_days.append({
        'Day': future_date.day,
        'Weekday': future_date.weekday(),
        'Month': future_date.month
    })

future_day_df = pd.DataFrame(future_days)
daily_predictions = model_daily.predict(future_day_df)

# --- 8. Plot Results ---

# Plot hourly prediction
plt.figure(figsize=(10, 4))
plt.plot(range(1, 25), hourly_predictions, marker='o')
plt.title("Predicted Energy Usage for Next 24 Hours")
plt.xlabel("Hour")
plt.ylabel("Energy (Wh)")
plt.grid(True)
plt.show()

# Plot daily prediction
plt.figure(figsize=(10, 4))
plt.plot(range(1, 8), daily_predictions, marker='o')
plt.title("Predicted Energy Usage for Next 7 Days")
plt.xlabel("Day")
plt.ylabel("Energy (Wh)")
plt.grid(True)
plt.show()

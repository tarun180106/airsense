import pandas as pd
import numpy as np

# Load clean data
df = pd.read_csv('data/bengaluru_clean.csv', index_col=0, parse_dates=True)

print("Shape before feature engineering:", df.shape)

# --- Lag features ---
lag_hours = [1, 3, 6, 12, 24, 48]
for lag in lag_hours:
    df[f'pm25_lag_{lag}h'] = df['PM2.5'].shift(lag)

# --- Rolling features ---
df['pm25_rolling_3h']  = df['PM2.5'].shift(1).rolling(window=3).mean()
df['pm25_rolling_6h']  = df['PM2.5'].shift(1).rolling(window=6).mean()
df['pm25_rolling_24h'] = df['PM2.5'].shift(1).rolling(window=24).mean()

# --- Rolling std (captures volatility) ---
df['pm25_std_24h'] = df['PM2.5'].shift(1).rolling(window=24).std()

# --- Interaction features ---
df['humidity_x_wind'] = df['NO2'] * df['windspeed'] if 'windspeed' in df.columns else df['NO2'] * df['O3']
df['temp_humidity']   = df['NO2'] * df['NH3']

# --- Drop rows with NaN from lag/rolling ---
df = df.dropna()

print("Shape after feature engineering:", df.shape)
print("\nNew columns added:")
print([col for col in df.columns if 'lag' in col or 'rolling' in col or 'std' in col])
print("\nFirst row of lag features:")
print(df[[c for c in df.columns if 'lag' in c]].head(1))

# Save
df.to_csv('data/bengaluru_features.csv')
print("\nSaved to data/bengaluru_features.csv")
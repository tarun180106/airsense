import pandas as pd
import matplotlib.pyplot as plt

# Load and filter Bengaluru
df = pd.read_csv('data/city_hour.csv')
df = df[df['City'] == 'Bengaluru'].copy()

# Drop useless columns
df = df.drop(columns=['City', 'Xylene', 'AQI_Bucket'])

# Convert datetime
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.set_index('Datetime')
df = df.sort_index()

# Reindex to full hourly range
full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='h')
df = df.reindex(full_range)

# Interpolate all missing values
df = df.interpolate(method='linear')

# Drop any remaining NaN at edges
df = df.dropna()

# Add time features
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)

print("Final shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nDate range:")
print("From:", df.index.min())
print("To:  ", df.index.max())
print("\nPM2.5 stats:")
print(df['PM2.5'].describe().round(2))

# Plot PM2.5
plt.figure(figsize=(14, 4))
df['PM2.5'].plot()
plt.title('PM2.5 levels in Bengaluru (2015-2020)')
plt.ylabel('PM2.5 (µg/m³)')
plt.axhline(y=15, color='red', linestyle='--', label='WHO safe limit')
plt.legend()
plt.tight_layout()
plt.savefig('data/pm25_kaggle.png')
plt.show()
plt.close()

# Hourly patterns
print("\nAverage PM2.5 by hour:")
print(df.groupby('hour')['PM2.5'].mean().round(2))

# Remove outliers — cap at 99th percentile
percentile_99 = df['PM2.5'].quantile(0.99)
print(f"\n99th percentile PM2.5: {percentile_99:.2f}")

# Flag outliers for anomaly detection later
df['is_outlier'] = (df['PM2.5'] > percentile_99).astype(int)
print(f"Outlier rows flagged: {df['is_outlier'].sum()}")

# Cap the values
df['PM2.5'] = df['PM2.5'].clip(upper=percentile_99)

print("\nPM2.5 stats after capping:")
print(df['PM2.5'].describe().round(2))
# Save
df.to_csv('data/bengaluru_clean.csv')
print("\nSaved to data/bengaluru_clean.csv")
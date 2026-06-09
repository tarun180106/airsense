import pandas as pd
import matplotlib.pyplot as plt

# Load the raw data
df = pd.read_csv('data/bangalore_air_quality.csv')

# Fix 1 — convert timestamp to datetime
df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

# Fix 2 — remove duplicate timestamps by averaging
df = df.groupby('timestamp').mean().reset_index()

print("Shape after deduplication:", df.shape)
print("Unique hours:", df['timestamp'].nunique())

# Fix 3 — set timestamp as index
df = df.set_index('timestamp')
df.index = pd.to_datetime(df.index)

# Fix 4 — reindex to fill ALL missing hours with NaN
full_range = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq='h',
    tz='UTC'
)
df = df.reindex(full_range)

print("Shape after reindexing to full hourly range:", df.shape)
print("Missing values after reindex:")
print(df.isnull().sum())

# Fix 5 — interpolate missing values
df = df.interpolate(method='linear')

print("\nMissing values after interpolation:")
print(df.isnull().sum())

# Save cleaned data
df.to_csv('data/bangalore_air_quality_clean.csv')
print("\nCleaned data saved!")
print(df.head(10))

# Plot PM2.5 over time
plt.figure(figsize=(14, 4))
df['pm25'].plot()
plt.title('PM2.5 levels in Bangalore (2022-2024)')
plt.ylabel('PM2.5 (µg/m³)')
plt.xlabel('Date')
plt.axhline(y=15, color='red', linestyle='--', label='WHO safe limit (15)')
plt.legend()
plt.tight_layout()
plt.savefig('data/pm25_over_time.png')
plt.show()
print("Plot saved!")

# Reload cleaned data
df = pd.read_csv('data/bangalore_air_quality_clean.csv', index_col=0, parse_dates=True)

# Add time features
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek    # 0=Monday, 6=Sunday
df['month'] = df.index.month
df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)

# Quick pattern check
print("Average PM2.5 by hour of day:")
print(df.groupby('hour')['pm25'].mean().round(2))

print("\nAverage PM2.5 by day of week (0=Mon, 6=Sun):")
print(df.groupby('day_of_week')['pm25'].mean().round(2))

# Save final dataset
df.to_csv('data/bangalore_final.csv')
print("\nFinal dataset saved!")
print("Shape:", df.shape)
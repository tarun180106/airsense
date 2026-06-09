import pandas as pd

# Load and filter for Bengaluru
df = pd.read_csv('data/city_hour.csv')
bangalore = df[df['City'] == 'Bengaluru'].copy()

print("Shape:", bangalore.shape)
print("\nColumns:", bangalore.columns.tolist())
print("\nDate range:")
print("From:", bangalore['Datetime'].min())
print("To:  ", bangalore['Datetime'].max())
print("\nMissing values:")
print(bangalore.isnull().sum())
print("\nFirst 5 rows:")
print(bangalore.head())
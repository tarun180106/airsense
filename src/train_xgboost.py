import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# Load featured dataset
df = pd.read_csv('data/bengaluru_features.csv', index_col=0, parse_dates=True)

# Define features and target
target = 'PM2.5'
drop_cols = ['AQI', 'is_outlier', target]
drop_cols = [c for c in drop_cols if c in df.columns]
features = [c for c in df.columns if c not in drop_cols]

X = df[features]
y = df[target]

# Chronological train/test split — no shuffling!
split_date = '2019-01-01'
X_train = X[X.index < split_date]
X_test  = X[X.index >= split_date]
y_train = y[y.index < split_date]
y_test  = y[y.index >= split_date]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")
print(f"Features used:    {len(features)}")


# Train XGBoost
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = (abs((y_test - y_pred) / y_test).mean()) * 100

print(f"\nModel Performance:")
print(f"MAE:  {mae:.2f} µg/m³")
print(f"RMSE: {rmse:.2f} µg/m³")
print(f"MAPE: {mape:.2f}%")

# Plot predictions vs actual
plt.figure(figsize=(14, 4))
y_test[:500].plot(label='Actual', alpha=0.7)
pd.Series(y_pred[:500], index=y_test.index[:500]).plot(label='Predicted', alpha=0.7)
plt.title('XGBoost — Actual vs Predicted PM2.5')
plt.ylabel('PM2.5 (µg/m³)')
plt.legend()
plt.tight_layout()
plt.savefig('data/xgboost_predictions.png')
plt.show()
plt.close()

# Feature importance
importance = pd.Series(model.feature_importances_, index=features)
importance = importance.sort_values(ascending=False).head(10)
print("\nTop 10 most important features:")
print(importance.round(4))

import joblib

# Save model and feature list
joblib.dump(model, 'data/xgboost_model.pkl')
joblib.dump(features, 'data/feature_names.pkl')
print("\nModel saved to data/xgboost_model.pkl")
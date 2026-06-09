import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

# Load model and data
model    = joblib.load('data/xgboost_model.pkl')
features = joblib.load('data/feature_names.pkl')

df = pd.read_csv('data/bengaluru_features.csv', index_col=0, parse_dates=True)

target   = 'PM2.5'
drop_cols = ['AQI', 'is_outlier', target]
drop_cols = [c for c in drop_cols if c in df.columns]
X = df[features]

# Use test set only
X_test = X[X.index >= '2019-01-01']

# SHAP explainer
print("Computing SHAP values...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test[:500])

# Plot 1 — Global feature importance
plt.figure()
shap.summary_plot(shap_values, X_test[:500], plot_type="bar", show=False)
plt.title("Global Feature Importance (SHAP)")
plt.tight_layout()
plt.savefig('data/shap_global.png')
plt.show()
plt.close()
print("Global SHAP plot saved!")

# Plot 2 — Detailed summary plot
plt.figure()
shap.summary_plot(shap_values, X_test[:500], show=False)
plt.tight_layout()
plt.savefig('data/shap_summary.png')
plt.show()
plt.close()
print("SHAP summary plot saved!")

# Plot 3 — Single prediction explanation
print("\nExplaining one single prediction...")
shap.initjs()
idx = 0
expected_value = explainer.expected_value
sv = shap_values[idx]

print(f"\nPrediction breakdown for {X_test.index[idx]}:")
feature_shap = sorted(zip(features, sv), key=lambda x: abs(x[1]), reverse=True)
for feat, val in feature_shap[:8]:
    direction = "↑ increases" if val > 0 else "↓ decreases"
    print(f"  {feat}: {direction} PM2.5 by {abs(val):.2f} µg/m³")
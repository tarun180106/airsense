from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import joblib
import shap
import sys
import os

sys.path.append(os.path.dirname(__file__))
from health_risk import get_risk_score

# Load model and features
model     = joblib.load('data/xgboost_model.pkl')
features  = joblib.load('data/feature_names.pkl')
explainer = shap.TreeExplainer(model)

# Load dataset
df        = pd.read_csv('data/bengaluru_features.csv', index_col=0, parse_dates=True)
drop_cols = ['AQI', 'is_outlier', 'PM2.5']
drop_cols = [c for c in drop_cols if c in df.columns]
X         = df[features]

app = FastAPI(title="AirSense API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
def root():
    return {"message": "AirSense API is running!"}

from datetime import datetime

@app.get("/forecast")
def forecast(date: str = None):
    """Returns 24 hours of predictions for a given date"""
    
    if date:
        try:
            selected = pd.Timestamp(date)
        except:
            return {"error": "Invalid date format. Use YYYY-MM-DD"}
    else:
        # Default to last available date
        selected = X.index[-1].normalize()

    # Filter 24 hours for that date
    day_data = X[X.index.date == selected.date()]

    if day_data.empty:
        return {
            "error": f"No data available for {date}. Dataset covers 2015-11-07 to 2020-07-01"
        }

    predictions = model.predict(day_data)

    result = []
    for timestamp, pred in zip(day_data.index, predictions):
        status = get_aqi_status(float(pred))
        result.append({
            "timestamp":      str(timestamp),
            "predicted_pm25": round(float(pred), 2),
            "hour":           int(timestamp.hour),
            "status":         status
        })

    return {
        "city":     "Bengaluru",
        "date":     str(selected.date()),
        "unit":     "µg/m³",
        "forecast": result
    }

def get_aqi_status(pm25):
    if pm25 <= 15:  return "Good"
    if pm25 <= 35:  return "Moderate"
    if pm25 <= 75:  return "Unhealthy"
    return "Dangerous"

@app.get("/explain")
def explain():
    recent      = X.tail(1)
    shap_values = explainer.shap_values(recent)
    sv          = shap_values[0]

    breakdown = []
    for feat, val in zip(features, sv):
        breakdown.append({
            "feature":    feat,
            "shap_value": round(float(val), 3),
            "direction":  "increases" if val > 0 else "decreases"
        })

    breakdown = sorted(breakdown, key=lambda x: abs(x['shap_value']), reverse=True)

    return {
        "timestamp":   str(X.index[-1]),
        "top_factors": breakdown[:8]
    }

@app.get("/health-risk")
def health_risk(date: str = None):
    if date:
        try:
            selected = pd.Timestamp(date)
            day_data = X[X.index.date == selected.date()]
            if day_data.empty:
                return {"error": f"No data for {date}"}
            pm25_pred = float(model.predict(day_data.tail(1))[0])
        except:
            return {"error": "Invalid date"}
    else:
        pm25_pred = float(model.predict(X.tail(1))[0])

    risks = get_risk_score(pm25_pred)
    return {
        "predicted_pm25": round(pm25_pred, 2),
        "date":           date or str(X.index[-1].date()),
        "risk_by_group":  risks
    }
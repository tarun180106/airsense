# AirSense 🌿
### Urban Air Quality Forecasting Engine — Bengaluru

A machine learning system that predicts PM2.5 air pollution 
24 hours ahead with explainable AI and health risk scoring.

**Live Demo:** https://tarun180106.github.io/airsense  
**API Docs:** https://airsense-km78.onrender.com/docs

## Features
- 24-hour PM2.5 forecasting using XGBoost (MAE: 3.99 µg/m³)
- SHAP explainability — know WHY the model predicted that
- Health risk scoring for 4 population groups
- Date-selectable forecast dashboard
- REST API with FastAPI

## Tech Stack
Python · XGBoost · SHAP · FastAPI · Chart.js · Render · GitHub Pages

## Results
| Model | MAE | RMSE |
|---|---|---|
| XGBoost | 3.99 µg/m³ | 7.97 µg/m³ |
| LSTM | 4.77 µg/m³ | 8.23 µg/m³ |
| Naive Baseline | 10.10 µg/m³ | 17.03 µg/m³ |

## Data
CPCB India via Kaggle — 40,736 hourly readings (2015–2020)

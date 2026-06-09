import pandas as pd
import numpy as np
import joblib

# WHO and CPCB based PM2.5 thresholds (µg/m³)
# Different groups have different sensitivity levels

RISK_THRESHOLDS = {
    "General Public": {
        "Good":      (0,  15),
        "Moderate":  (15, 35),
        "Unhealthy": (35, 75),
        "Dangerous": (75, float('inf'))
    },
    "Elderly": {
        "Good":      (0,  10),
        "Moderate":  (10, 25),
        "Unhealthy": (25, 55),
        "Dangerous": (55, float('inf'))
    },
    "Asthmatic": {
        "Good":      (0,  8),
        "Moderate":  (8,  20),
        "Unhealthy": (20, 45),
        "Dangerous": (45, float('inf'))
    },
    "Children": {
        "Good":      (0,  10),
        "Moderate":  (10, 25),
        "Unhealthy": (25, 50),
        "Dangerous": (50, float('inf'))
    }
}

# Color mapping for frontend
RISK_COLORS = {
    "Good":      "#22c55e",   # green
    "Moderate":  "#f59e0b",   # amber
    "Unhealthy": "#ef4444",   # red
    "Dangerous": "#7c3aed"    # purple
}

def get_risk_score(pm25_value):
    """
    Takes a PM2.5 value and returns risk assessment
    for all population groups
    """
    results = {}

    for group, thresholds in RISK_THRESHOLDS.items():
        for level, (low, high) in thresholds.items():
            if low <= pm25_value < high:
                # Numeric score 0-100 within the band
                band_range = high - low if high != float('inf') else 50
                position   = min((pm25_value - low) / band_range, 1.0)

                base_scores = {"Good": 0, "Moderate": 33, "Unhealthy": 66, "Dangerous": 95}
                score = base_scores[level] + position * 33

                results[group] = {
                    "pm25":       pm25_value,
                    "level":      level,
                    "score":      round(min(score, 100), 1),
                    "color":      RISK_COLORS[level],
                    "advice":     get_advice(group, level)
                }
                break

    return results

def get_advice(group, level):
    """Returns actionable advice per group and risk level"""
    advice = {
        "General Public": {
            "Good":      "Air quality is good. Enjoy outdoor activities.",
            "Moderate":  "Unusually sensitive people should limit prolonged outdoor exertion.",
            "Unhealthy": "Reduce prolonged outdoor exertion. Take breaks indoors.",
            "Dangerous": "Avoid all outdoor activities. Keep windows closed."
        },
        "Elderly": {
            "Good":      "Air quality is good for outdoor walks.",
            "Moderate":  "Consider limiting long outdoor activities.",
            "Unhealthy": "Stay indoors. Avoid physical exertion outside.",
            "Dangerous": "Do not go outside. Seek medical advice if experiencing symptoms."
        },
        "Asthmatic": {
            "Good":      "Good day for outdoor activities. Carry inhaler as usual.",
            "Moderate":  "Keep rescue inhaler accessible. Monitor symptoms.",
            "Unhealthy": "Avoid outdoor exertion. Use preventive inhaler if prescribed.",
            "Dangerous": "Stay indoors. Contact doctor if symptoms worsen."
        },
        "Children": {
            "Good":      "Safe for outdoor play and sports.",
            "Moderate":  "Limit intense outdoor physical activity.",
            "Unhealthy": "Move play indoors. Avoid outdoor sports.",
            "Dangerous": "Keep children indoors. Close school windows."
        }
    }
    return advice[group][level]

# Test with different PM2.5 values
test_values = [12, 28, 55, 90]

for pm25 in test_values:
    print(f"\nPM2.5 = {pm25} µg/m³")
    print("-" * 45)
    risks = get_risk_score(pm25)
    for group, info in risks.items():
        print(f"  {group:20s} → {info['level']:10s} (score: {info['score']}) | {info['advice']}")

# Save as importable module
print("\n\nHealth risk module ready!")
print("This will be imported directly by our FastAPI backend.")
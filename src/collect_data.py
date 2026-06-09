import requests
import pandas as pd
import json
import time

API_KEY = "73335457697531ae11a384ad8afffd5de6d3e9b59305ea2f46dc230da9175c14"

def get_measurements(sensor_id, date_from, date_to):
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/hours"
    all_results = []
    page = 1

    while True:
        params = {
            "date_from": date_from,
            "date_to": date_to,
            "limit": 1000,
            "page": page
        }
        headers = {"X-API-Key": API_KEY}
        response = requests.get(url, params=params, headers=headers)
        data = response.json()

        results = data.get('results', [])
        if not results:
            break

        all_results.extend(results)
        print(f"Sensor {sensor_id} — page {page} fetched ({len(all_results)} records so far)")
        page += 1
        time.sleep(1)

    return all_results

def parse_measurements(results, station_name):
    rows = []
    for r in results:
        rows.append({
            "timestamp": r['period']['datetimeFrom']['utc'],
            "pm25": r['value'],
            "station": station_name
        })
    return pd.DataFrame(rows)

def get_weather(date_from, date_to):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 12.97,
        "longitude": 77.59,
        "start_date": date_from,
        "end_date": date_to,
        "hourly": "temperature_2m,relativehumidity_2m,windspeed_10m,winddirection_10m,pressure_msl",
        "timezone": "Asia/Kolkata"
    }
    response = requests.get(url, params=params)
    data = response.json()

    df = pd.DataFrame({
        "timestamp": data['hourly']['time'],
        "temperature": data['hourly']['temperature_2m'],
        "humidity": data['hourly']['relativehumidity_2m'],
        "windspeed": data['hourly']['windspeed_10m'],
        "winddirection": data['hourly']['winddirection_10m'],
        "pressure": data['hourly']['pressure_msl']
    })
    return df

def main():
    DATE_FROM = "2022-01-01"
    DATE_TO = "2024-01-01"

    print("Fetching BTM Layout sensor data...")
    btm_results = get_measurements(14635, DATE_FROM, DATE_TO)
    btm_df = parse_measurements(btm_results, "BTM Layout")

    print("Fetching Peenya sensor data...")
    peenya_results = get_measurements(12235370, DATE_FROM, DATE_TO)
    peenya_df = parse_measurements(peenya_results, "Peenya")

    print("Fetching weather data...")
    weather_df = get_weather("2022-01-01", "2024-01-01")

    # Combine both stations
    pollution_df = pd.concat([btm_df, peenya_df])
    pollution_df['timestamp'] = pd.to_datetime(pollution_df['timestamp'], utc=True)

    # Filter only 2022 onwards
    cutoff = pd.Timestamp("2022-01-01", tz="UTC")
    pollution_df = pollution_df[pollution_df['timestamp'] >= cutoff]

    # Round timestamps to nearest hour to fix :30 offset mismatch
    pollution_df['timestamp'] = pollution_df['timestamp'].dt.round('h')
    pollution_df = pollution_df.groupby('timestamp')['pm25'].mean().reset_index()

    # Fix weather timestamps
    weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp']).dt.tz_localize('Asia/Kolkata').dt.tz_convert('UTC').dt.round('h')

    # Debug check
    print("\nPollution timestamps sample:")
    print(pollution_df['timestamp'].head())
    print("\nWeather timestamps sample:")
    print(weather_df['timestamp'].head())

    # Merge
    merged_df = pd.merge(pollution_df, weather_df, on='timestamp', how='inner')

    print(f"\nFinal dataset shape: {merged_df.shape}")
    print(merged_df.head())

    merged_df.to_csv('data/bangalore_air_quality.csv', index=False)
    print("\nData saved to data/bangalore_air_quality.csv")

main()
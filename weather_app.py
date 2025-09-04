"""
Weather Prediction App for Airports
====================================

A comprehensive weather prediction tool that integrates live meteorological 
and aviation datasets to provide accurate short-term forecasts for airports.
Features multiple ML models, hyperparameter tuning, and visual analytics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_collector import WeatherDataCollector
from ml_models import WeatherPredictor
from dashboard import WeatherDashboard

def main():
    """Main function to run the weather prediction app"""
    print("🌤️  Weather Prediction App for Airports")
    print("=" * 50)
    
    # Initialize components
    collector = WeatherDataCollector()
    predictor = WeatherPredictor()
    
    # Example usage
    print("\n1. Collecting weather data for JFK...")
    weather_data = collector.collect_weather_data('KJFK')
    print(f"Current weather at {weather_data['airport_name']}:")
    print(f"  Temperature: {weather_data['temperature']:.1f}°C")
    print(f"  Pressure: {weather_data['pressure']:.1f} hPa")
    print(f"  Wind: {weather_data['wind_speed']:.1f} kt")
    
    print("\n2. Training ML models...")
    # Generate training data
    historical_data = pd.DataFrame()
    for airport in ['KJFK', 'KLAX', 'KORD']:
        airport_data = collector.generate_historical_data(airport, days=7)
        historical_data = pd.concat([historical_data, airport_data])
    
    # Prepare features
    features = predictor.prepare_features(historical_data.copy())
    target = historical_data['temperature']  # Predict temperature
    
    # Split and train
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    model_results = predictor.train_models(X_train, y_train, X_val, y_val)
    
    print("\n3. Model Performance Summary:")
    for model_name, results in model_results.items():
        print(f"  {model_name}:")
        print(f"    RMSE: {results['rmse']:.3f}")
        print(f"    R²: {results['r2']:.3f}")
        print(f"    MAE: {results['mae']:.3f}")
    
    print("\n4. Cross-validation Results:")
    cv_results = predictor.cross_validate_models(features, target)
    for model_name, results in cv_results.items():
        print(f"  {model_name}:")
        print(f"    CV RMSE: {results['rmse_mean']:.3f} (+/- {results['rmse_std'] * 2:.3f})")
        print(f"    CV R²: {results['r2_mean']:.3f} (+/- {results['r2_std'] * 2:.3f})")
    
    print("\n5. Starting interactive dashboard...")
    print("   Open your browser to http://localhost:8050")
    
    # Launch dashboard
    dashboard = WeatherDashboard()
    dashboard.run(debug=False, port=8050)

def run_cli_mode():
    """Run the app in command-line interface mode"""
    print("🌤️  Weather Prediction App - CLI Mode")
    print("=" * 40)
    
    collector = WeatherDataCollector()
    predictor = WeatherPredictor()
    
    # Get user input
    print("\nAvailable airports:")
    for code, info in collector.airports_data.items():
        print(f"  {code}: {info['name']}")
    
    airport_code = input("\nEnter airport code (e.g., KJFK): ").upper()
    
    if airport_code not in collector.airports_data:
        print(f"Airport {airport_code} not found!")
        return
    
    # Collect current weather
    print(f"\nCollecting weather data for {airport_code}...")
    weather_data = collector.collect_weather_data(airport_code)
    
    print(f"\nCurrent weather at {weather_data['airport_name']}:")
    print(f"  Temperature: {weather_data['temperature']:.1f}°C")
    print(f"  Dewpoint: {weather_data['dewpoint']:.1f}°C")
    print(f"  Pressure: {weather_data['pressure']:.1f} hPa")
    print(f"  Wind: {weather_data['wind_speed']:.1f} kt from {weather_data['wind_direction']:.0f}°")
    print(f"  Visibility: {weather_data['visibility']:.1f} mi")
    print(f"  Ceiling: {weather_data['ceiling']:.0f} ft")
    print(f"  Weather: {weather_data['weather']}")
    
    # Generate prediction
    print(f"\nGenerating weather prediction...")
    historical_data = collector.generate_historical_data(airport_code, days=30)
    
    # Prepare features for training
    features = predictor.prepare_features(historical_data.copy())
    target = historical_data['temperature']
    
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    model_results = predictor.train_models(X_train, y_train, X_val, y_val)
    
    print(f"\nModel Performance:")
    best_model = None
    best_r2 = -float('inf')
    
    for model_name, results in model_results.items():
        print(f"  {model_name}:")
        print(f"    RMSE: {results['rmse']:.3f}")
        print(f"    R²: {results['r2']:.3f}")
        print(f"    MAE: {results['mae']:.3f}")
        
        if results['r2'] > best_r2:
            best_r2 = results['r2']
            best_model = model_name
    
    print(f"\nBest performing model: {best_model} (R² = {best_r2:.3f})")
    
    # Make prediction for current weather
    # Create a single row DataFrame with the same structure as training data
    current_weather_df = pd.DataFrame([{
        'timestamp': weather_data['data_timestamp'],
        'temperature': weather_data['temperature'],
        'dewpoint': weather_data['dewpoint'],
        'pressure': weather_data['pressure'],
        'wind_speed': weather_data['wind_speed'],
        'wind_direction': weather_data['wind_direction'],
        'visibility': weather_data['visibility'],
        'ceiling': weather_data['ceiling'],
        'weather': weather_data['weather']
    }])
    
    # Prepare features for prediction using the same feature preparation as training
    current_features = predictor.prepare_features(current_weather_df)
    
    # Ensure the features match exactly what was used in training
    # Add missing columns with default values
    for col in features.columns:
        if col not in current_features.columns:
            current_features[col] = 0
    
    # Reorder columns to match training data
    current_features = current_features[features.columns]
    
    prediction = predictor.predict_weather(current_features, best_model)
    
    print(f"\nPredicted temperature for current conditions: {prediction[0]:.1f}°C")
    print(f"Actual temperature: {weather_data['temperature']:.1f}°C")
    print(f"Prediction error: {abs(prediction[0] - weather_data['temperature']):.1f}°C")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        run_cli_mode()
    else:
        main()

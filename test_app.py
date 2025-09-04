"""
Test script for Weather Prediction App
=====================================

Tests all major functionality of the weather prediction app.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_collector import WeatherDataCollector
from ml_models import WeatherPredictor
import pandas as pd

def test_data_collection():
    """Test weather data collection"""
    print("Testing data collection...")
    collector = WeatherDataCollector()
    
    # Test airport data loading
    assert len(collector.airports_data) > 0, "No airports loaded"
    print(f"✓ Loaded {len(collector.airports_data)} airports")
    
    # Test weather data collection
    weather_data = collector.collect_weather_data('KJFK')
    assert 'temperature' in weather_data, "Temperature not in weather data"
    assert 'pressure' in weather_data, "Pressure not in weather data"
    print(f"✓ Collected weather data for {weather_data['airport_name']}")
    
    # Test historical data generation
    historical_data = collector.generate_historical_data('KJFK', days=1)
    assert len(historical_data) == 24, f"Expected 24 hours, got {len(historical_data)}"
    print(f"✓ Generated {len(historical_data)} hours of historical data")
    
    return True

def test_ml_models():
    """Test machine learning models"""
    print("\nTesting ML models...")
    collector = WeatherDataCollector()
    predictor = WeatherPredictor()
    
    # Generate training data
    historical_data = collector.generate_historical_data('KJFK', days=7)
    
    # Prepare features
    features = predictor.prepare_features(historical_data.copy())
    target = historical_data['temperature']
    
    assert len(features) == len(target), "Features and target length mismatch"
    print(f"✓ Prepared {len(features)} samples with {len(features.columns)} features")
    
    # Test model training
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    model_results = predictor.train_models(X_train, y_train, X_val, y_val)
    
    assert len(model_results) == 3, f"Expected 3 models, got {len(model_results)}"
    print(f"✓ Trained {len(model_results)} models")
    
    # Test predictions
    for model_name, results in model_results.items():
        assert 'rmse' in results, f"RMSE not in {model_name} results"
        assert 'r2' in results, f"R² not in {model_name} results"
        assert results['r2'] >= 0, f"Invalid R² score for {model_name}"
        print(f"  {model_name}: RMSE={results['rmse']:.3f}, R²={results['r2']:.3f}")
    
    # Test cross-validation
    cv_results = predictor.cross_validate_models(features, target, cv=3)
    assert len(cv_results) == 3, f"Expected 3 CV results, got {len(cv_results)}"
    print(f"✓ Cross-validation completed for {len(cv_results)} models")
    
    return True

def test_prediction_workflow():
    """Test complete prediction workflow"""
    print("\nTesting prediction workflow...")
    collector = WeatherDataCollector()
    predictor = WeatherPredictor()
    
    # Collect current weather
    weather_data = collector.collect_weather_data('KJFK')
    
    # Generate historical data for training
    historical_data = collector.generate_historical_data('KJFK', days=30)
    
    # Prepare features
    features = predictor.prepare_features(historical_data.copy())
    target = historical_data['temperature']
    
    # Train models
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    
    model_results = predictor.train_models(X_train, y_train, X_val, y_val)
    
    # Make prediction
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
    
    current_features = predictor.prepare_features(current_weather_df)
    
    # Ensure feature consistency
    for col in features.columns:
        if col not in current_features.columns:
            current_features[col] = 0
    current_features = current_features[features.columns]
    
    # Get best model
    best_model = max(model_results.keys(), key=lambda x: model_results[x]['r2'])
    prediction = predictor.predict_weather(current_features, best_model)
    
    assert len(prediction) == 1, f"Expected 1 prediction, got {len(prediction)}"
    assert isinstance(prediction[0], (int, float)), f"Invalid prediction type: {type(prediction[0])}"
    print(f"✓ Generated prediction: {prediction[0]:.1f}°C using {best_model}")
    
    return True

def main():
    """Run all tests"""
    print("🧪 Weather Prediction App - Test Suite")
    print("=" * 40)
    
    try:
        test_data_collection()
        test_ml_models()
        test_prediction_workflow()
        
        print("\n🎉 All tests passed!")
        print("The weather prediction app is working correctly.")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

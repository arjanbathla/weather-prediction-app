"""
Multi-Day Weather Forecast Module
================================

Extends the weather prediction app to provide forecasts for the next few days.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from data_collector import WeatherDataCollector
from ml_models import WeatherPredictor
import warnings
warnings.filterwarnings('ignore')

class MultiDayForecaster:
    """Multi-day weather forecasting capabilities"""
    
    def __init__(self):
        self.collector = WeatherDataCollector()
        self.predictor = WeatherPredictor()
        self.trained_models = {}
    
    def generate_multi_day_forecast(self, airport_code, days=7):
        """Generate weather forecast for the next few days"""
        print(f"🌤️  Generating {days}-day weather forecast for {airport_code}")
        print("=" * 60)
        
        # Collect current weather data
        current_weather = self.collector.collect_weather_data(airport_code)
        print(f"\n📍 Current Weather at {current_weather['airport_name']}:")
        print(f"   Temperature: {current_weather['temperature']:.1f}°C")
        print(f"   Pressure: {current_weather['pressure']:.1f} hPa")
        print(f"   Wind: {current_weather['wind_speed']:.1f} kt from {current_weather['wind_direction']:.0f}°")
        print(f"   Visibility: {current_weather['visibility']:.1f} mi")
        print(f"   Weather: {current_weather['weather']}")
        
        # Generate historical data for training
        print(f"\n🤖 Training ML models on historical data...")
        historical_data = self.collector.generate_historical_data(airport_code, days=30)
        
        # Prepare features and train models
        features = self.predictor.prepare_features(historical_data.copy())
        target = historical_data['temperature']
        
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            features, target, test_size=0.2, random_state=42
        )
        
        # Train models
        model_results = self.predictor.train_models(X_train, y_train, X_val, y_val)
        self.trained_models = model_results
        
        # Generate forecast data for next few days
        print(f"\n📅 Generating {days}-day forecast...")
        forecast_data = self._generate_forecast_data(airport_code, days)
        
        # Make predictions for each day
        forecasts = []
        for i, day_data in enumerate(forecast_data):
            day_features = self.predictor.prepare_features(day_data.copy())
            
            # Ensure feature consistency
            for col in features.columns:
                if col not in day_features.columns:
                    day_features[col] = 0
            day_features = day_features[features.columns]
            
            # Get predictions from all models
            day_predictions = {}
            for model_name, model_info in model_results.items():
                prediction = model_info['model'].predict(day_features)
                day_predictions[model_name] = prediction[0]
            
            # Use best model for final prediction
            best_model = max(model_results.keys(), key=lambda x: model_results[x]['r2'])
            final_prediction = day_predictions[best_model]
            
            forecasts.append({
                'date': day_data['timestamp'].iloc[0],
                'day': i + 1,
                'temperature': final_prediction,
                'all_predictions': day_predictions,
                'best_model': best_model
            })
        
        return forecasts, current_weather
    
    def _generate_forecast_data(self, airport_code, days):
        """Generate forecast data for the next few days"""
        forecast_data = []
        base_time = datetime.now()
        
        for day in range(days):
            # Generate hourly data for each day
            day_data = []
            for hour in range(24):
                timestamp = base_time + timedelta(days=day, hours=hour)
                
                # Simulate realistic weather patterns with daily cycles
                np.random.seed(hash(airport_code + str(day) + str(hour)) % 2**32)
                
                # Temperature with daily cycle (warmer during day, cooler at night)
                daily_temp = 20 + 8 * np.sin(2 * np.pi * hour / 24 - np.pi/2)
                temp = daily_temp + np.random.normal(0, 2)
                
                # Add seasonal variation
                day_of_year = timestamp.timetuple().tm_yday
                seasonal_temp = 2 * np.sin(2 * np.pi * day_of_year / 365)
                temp += seasonal_temp
                
                day_data.append({
                    'timestamp': timestamp,
                    'temperature': temp,
                    'dewpoint': temp - np.random.uniform(2, 6),
                    'pressure': 1013.25 + np.random.normal(0, 3),
                    'wind_speed': np.random.exponential(4),
                    'wind_direction': np.random.uniform(0, 360),
                    'visibility': np.random.uniform(8, 15),
                    'ceiling': np.random.uniform(2000, 10000),
                    'hour': hour,
                    'day_of_year': day_of_year,
                    'month': timestamp.month
                })
            
            forecast_data.append(pd.DataFrame(day_data))
        
        return forecast_data
    
    def display_forecast(self, forecasts, current_weather):
        """Display the multi-day forecast in a formatted way"""
        print(f"\n📊 {len(forecasts)}-Day Weather Forecast")
        print("=" * 60)
        
        # Display forecast table
        print(f"{'Day':<4} {'Date':<12} {'Temp (°C)':<10} {'Model':<15} {'Confidence':<10}")
        print("-" * 60)
        
        for forecast in forecasts:
            date_str = forecast['date'].strftime('%Y-%m-%d')
            temp = forecast['temperature']
            model = forecast['best_model']
            
            # Calculate confidence based on model agreement
            predictions = list(forecast['all_predictions'].values())
            std_dev = np.std(predictions)
            confidence = max(0, 100 - std_dev * 10)  # Higher confidence for lower std dev
            
            print(f"{forecast['day']:<4} {date_str:<12} {temp:<10.1f} {model:<15} {confidence:<10.1f}%")
        
        # Display detailed predictions
        print(f"\n🔍 Detailed Predictions:")
        print("-" * 40)
        
        for forecast in forecasts:
            date_str = forecast['date'].strftime('%A, %B %d, %Y')
            print(f"\n📅 {date_str} (Day {forecast['day']}):")
            print(f"   🌡️  Predicted Temperature: {forecast['temperature']:.1f}°C")
            print(f"   🤖 Best Model: {forecast['best_model']}")
            
            print(f"   📊 All Model Predictions:")
            for model_name, prediction in forecast['all_predictions'].items():
                print(f"      {model_name}: {prediction:.1f}°C")
        
        # Show model performance
        print(f"\n📈 Model Performance Summary:")
        print("-" * 40)
        for model_name, results in self.trained_models.items():
            print(f"   {model_name}:")
            print(f"      RMSE: {results['rmse']:.3f}")
            print(f"      R²: {results['r2']:.3f}")
            print(f"      MAE: {results['mae']:.3f}")
    
    def create_forecast_visualization(self, forecasts, airport_name):
        """Create visualization of the multi-day forecast"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Set up the plot
            plt.style.use('seaborn-v0_8')
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Extract data for plotting
            days = [f"Day {f['day']}" for f in forecasts]
            temperatures = [f['temperature'] for f in forecasts]
            dates = [f['date'].strftime('%m/%d') for f in forecasts]
            
            # Plot 1: Temperature forecast
            ax1.plot(days, temperatures, marker='o', linewidth=2, markersize=8, color='#2E86AB')
            ax1.set_title(f'7-Day Temperature Forecast - {airport_name}', fontsize=16, fontweight='bold')
            ax1.set_xlabel('Day', fontsize=12)
            ax1.set_ylabel('Temperature (°C)', fontsize=12)
            ax1.grid(True, alpha=0.3)
            ax1.set_xticklabels(dates, rotation=45)
            
            # Add temperature values on points
            for i, (day, temp) in enumerate(zip(days, temperatures)):
                ax1.annotate(f'{temp:.1f}°C', (day, temp), textcoords="offset points", 
                            xytext=(0,10), ha='center', fontsize=10, fontweight='bold')
            
            # Plot 2: Model predictions comparison
            model_names = list(self.trained_models.keys())
            colors = ['#A23B72', '#F18F01', '#C73E1D']
            
            for i, forecast in enumerate(forecasts):
                predictions = [forecast['all_predictions'][model] for model in model_names]
                x_pos = [i + 0.2*j for j in range(len(model_names))]
                ax2.bar(x_pos, predictions, width=0.15, 
                       color=colors, alpha=0.7, label=model_names if i == 0 else "")
            
            ax2.set_title('Model Predictions Comparison', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Day', fontsize=12)
            ax2.set_ylabel('Temperature (°C)', fontsize=12)
            ax2.set_xticks(range(len(forecasts)))
            ax2.set_xticklabels([f"Day {f['day']}" for f in forecasts])
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'weather_forecast_{airport_name.replace(" ", "_")}.png', 
                       dpi=300, bbox_inches='tight')
            print(f"\n📊 Forecast visualization saved as 'weather_forecast_{airport_name.replace(' ', '_')}.png'")
            
        except ImportError:
            print("\n📊 Matplotlib not available for visualization")
        except Exception as e:
            print(f"\n📊 Visualization error: {e}")

def main():
    """Main function to run multi-day forecast"""
    forecaster = MultiDayForecaster()
    
    # Get user input
    print("🌤️  Multi-Day Weather Forecast")
    print("=" * 40)
    
    airports = {
        'KJFK': 'John F. Kennedy International',
        'KLAX': 'Los Angeles International', 
        'KORD': 'Chicago O\'Hare International',
        'KDFW': 'Dallas/Fort Worth International',
        'KATL': 'Hartsfield-Jackson Atlanta International'
    }
    
    print("\nAvailable airports:")
    for code, name in airports.items():
        print(f"  {code}: {name}")
    
    airport_code = input("\nEnter airport code (e.g., KJFK): ").upper()
    
    if airport_code not in airports:
        print(f"Airport {airport_code} not found!")
        return
    
    # Generate forecast
    forecasts, current_weather = forecaster.generate_multi_day_forecast(airport_code, days=7)
    
    # Display results
    forecaster.display_forecast(forecasts, current_weather)
    
    # Create visualization
    forecaster.create_forecast_visualization(forecasts, current_weather['airport_name'])

if __name__ == "__main__":
    main()

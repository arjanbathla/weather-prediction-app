# Weather Prediction App for Airports

A comprehensive Python-based weather prediction tool that integrates live meteorological and aviation datasets to provide accurate short-term forecasts for airports. The application features multiple machine learning models, hyperparameter tuning, and visual analytics dashboards.

## Features

### 🌤️ Weather Data Integration
- **METAR Data**: Integration with aviation weather reports
- **OpenWeatherMap API**: Real-time meteorological data
- **Multiple Airports**: Support for major US airports (JFK, LAX, ORD, DFW, ATL, LAS, PHX, SEA)
- **Historical Data**: Simulated historical weather patterns for model training

### 🤖 Machine Learning Models
- **Linear Regression**: Baseline model for temperature prediction
- **Random Forest**: Ensemble method with hyperparameter tuning
- **Gradient Boosting**: Advanced boosting algorithm with cross-validation
- **Hyperparameter Tuning**: Grid search optimization for best performance
- **Cross-Validation**: 5-fold CV for robust model evaluation

### 📊 Visual Analytics Dashboard
- **Interactive Web Interface**: Built with Dash and Plotly
- **Model Performance Comparison**: RMSE and R² score visualization
- **Feature Importance Analysis**: Understanding model decision factors
- **Prediction vs Actual**: Real-time comparison charts
- **Performance Metrics Table**: Detailed model evaluation

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd WeatherApp
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Optional: Set up OpenWeatherMap API**:
   - Get API key from [OpenWeatherMap](https://openweathermap.org/api)
   - Create `.env` file with your API key:
     ```
     OPENWEATHER_API_KEY=your_api_key_here
     ```

## Usage

### Web Dashboard Mode (Default)
```bash
python weather_app.py
```
Then open your browser to `http://localhost:8050`

### Command Line Interface Mode
```bash
python weather_app.py --cli
```

## Project Structure

```
WeatherApp/
├── weather_app.py          # Main application entry point
├── data_collector.py       # Weather data collection and processing
├── ml_models.py           # Machine learning models and training
├── dashboard.py           # Interactive web dashboard
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Key Components

### WeatherDataCollector
- Collects weather data from multiple sources
- Simulates realistic weather patterns for demonstration
- Handles data preprocessing and feature engineering

### WeatherPredictor
- Implements multiple ML algorithms
- Performs hyperparameter tuning with GridSearchCV
- Provides cross-validation and model evaluation
- Supports model persistence and loading

### WeatherDashboard
- Interactive web interface using Dash
- Real-time visualization of predictions
- Model performance comparison charts
- Feature importance analysis

## Model Performance

The application evaluates models using:
- **RMSE (Root Mean Square Error)**: Lower is better
- **R² Score**: Higher is better (closer to 1.0)
- **MAE (Mean Absolute Error)**: Lower is better
- **Cross-Validation**: 5-fold CV for robust evaluation

## API Integration

### OpenWeatherMap (Optional)
- Real-time weather data
- Requires API key
- Falls back to simulated data if unavailable

### METAR Data (Simulated)
- Aviation weather reports
- Airport-specific conditions
- Realistic weather patterns

## Customization

### Adding New Airports
Edit `data_collector.py` and add airport information:
```python
airports = {
    'KXXX': {'name': 'Your Airport', 'lat': latitude, 'lon': longitude}
}
```

### Adding New Models
Edit `ml_models.py` and add to the models dictionary:
```python
self.models = {
    'Your Model': YourModelClass(),
    # ... existing models
}
```

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **matplotlib/seaborn**: Static plotting
- **plotly**: Interactive visualizations
- **dash**: Web application framework
- **requests**: HTTP library for API calls

## License

This project is for educational and demonstration purposes.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Future Enhancements

- [ ] Real METAR API integration
- [ ] Additional weather parameters (humidity, precipitation)
- [ ] Time series forecasting (LSTM, ARIMA)
- [ ] Real-time data streaming
- [ ] Mobile app interface
- [ ] Weather alert system
- [ ] Multi-airport comparison
- [ ] Export functionality for reports

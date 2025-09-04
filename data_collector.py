"""
Data Collection Module for Weather Prediction App
=================================================

Handles collection and processing of meteorological and aviation data
from multiple sources including METAR, OpenWeatherMap, and other APIs.
"""

import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class WeatherDataCollector:
    """Collects and processes weather data from multiple sources"""
    
    def __init__(self, openweather_api_key=None):
        self.openweather_api_key = openweather_api_key
        self.airports_data = self._load_airports_data()
    
    def _load_airports_data(self):
        """Load major airports data"""
        airports = {
            'KJFK': {'name': 'John F. Kennedy International', 'lat': 40.6413, 'lon': -73.7781},
            'KLAX': {'name': 'Los Angeles International', 'lat': 33.9425, 'lon': -118.4081},
            'KORD': {'name': 'Chicago O\'Hare International', 'lat': 41.9786, 'lon': -87.9048},
            'KDFW': {'name': 'Dallas/Fort Worth International', 'lat': 32.8968, 'lon': -97.0380},
            'KATL': {'name': 'Hartsfield-Jackson Atlanta International', 'lat': 33.6407, 'lon': -84.4277},
            'KLAS': {'name': 'McCarran International', 'lat': 36.0840, 'lon': -115.1537},
            'KPHX': {'name': 'Phoenix Sky Harbor International', 'lat': 33.4342, 'lon': -112.0116},
            'KSEA': {'name': 'Seattle-Tacoma International', 'lat': 47.4502, 'lon': -122.3088},
            'KMIA': {'name': 'Miami International', 'lat': 25.7959, 'lon': -80.2870},
            'KBOS': {'name': 'Logan International', 'lat': 42.3656, 'lon': -71.0096}
        }
        return airports
    
    def get_metar_data(self, airport_code):
        """Fetch METAR data for airport"""
        try:
            # Simulated METAR data - in production, use actual METAR service
            metar_data = self._simulate_metar_data(airport_code)
            return metar_data
        except Exception as e:
            print(f"Error fetching METAR data for {airport_code}: {e}")
            return None
    
    def _simulate_metar_data(self, airport_code):
        """Simulate realistic METAR data for demonstration"""
        np.random.seed(hash(airport_code) % 2**32)
        
        # Simulate weather conditions
        temp = np.random.normal(20, 10)  # Temperature in Celsius
        dewpoint = temp - np.random.uniform(2, 8)  # Dewpoint
        pressure = np.random.normal(1013.25, 10)  # Pressure in hPa
        wind_speed = np.random.exponential(5)  # Wind speed in knots
        wind_direction = np.random.uniform(0, 360)  # Wind direction
        visibility = np.random.uniform(5, 15)  # Visibility in miles
        ceiling = np.random.uniform(1000, 10000)  # Ceiling in feet
        
        # Weather phenomena
        weather_codes = ['', 'RA', 'SN', 'FG', 'BR', 'HZ', 'TS']
        weather = np.random.choice(weather_codes, p=[0.6, 0.15, 0.05, 0.1, 0.05, 0.03, 0.02])
        
        return {
            'airport': airport_code,
            'temperature': round(temp, 1),
            'dewpoint': round(dewpoint, 1),
            'pressure': round(pressure, 2),
            'wind_speed': round(wind_speed, 1),
            'wind_direction': round(wind_direction, 0),
            'visibility': round(visibility, 1),
            'ceiling': round(ceiling, 0),
            'weather': weather,
            'timestamp': datetime.now()
        }
    
    def get_openweather_data(self, lat, lon):
        """Fetch data from OpenWeatherMap API"""
        if not self.openweather_api_key:
            return self._simulate_openweather_data()
        
        try:
            url = f"http://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={self.openweather_api_key}&units=metric"
            response = requests.get(url)
            data = response.json()
            
            return {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'wind_speed': data['wind']['speed'],
                'wind_direction': data['wind'].get('deg', 0),
                'visibility': data.get('visibility', 10000) / 1000,  # Convert to km
                'clouds': data['clouds']['all'],
                'weather_main': data['weather'][0]['main'],
                'timestamp': datetime.now()
            }
        except Exception as e:
            print(f"Error fetching OpenWeather data: {e}")
            return self._simulate_openweather_data()
    
    def _simulate_openweather_data(self):
        """Simulate OpenWeather data for demonstration"""
        return {
            'temperature': np.random.normal(20, 10),
            'humidity': np.random.uniform(30, 90),
            'pressure': np.random.normal(1013.25, 10),
            'wind_speed': np.random.exponential(5),
            'wind_direction': np.random.uniform(0, 360),
            'visibility': np.random.uniform(5, 15),
            'clouds': np.random.uniform(0, 100),
            'weather_main': np.random.choice(['Clear', 'Clouds', 'Rain', 'Snow', 'Fog']),
            'timestamp': datetime.now()
        }
    
    def collect_weather_data(self, airport_code, hours_back=24):
        """Collect comprehensive weather data for an airport"""
        airport_info = self.airports_data.get(airport_code)
        if not airport_info:
            raise ValueError(f"Airport {airport_code} not found")
        
        # Collect current data
        metar_data = self.get_metar_data(airport_code)
        openweather_data = self.get_openweather_data(airport_info['lat'], airport_info['lon'])
        
        # Combine data
        combined_data = {
            'airport_code': airport_code,
            'airport_name': airport_info['name'],
            'latitude': airport_info['lat'],
            'longitude': airport_info['lon'],
            **metar_data,
            **{f'ow_{k}': v for k, v in openweather_data.items() if k != 'timestamp'},
            'data_timestamp': datetime.now()
        }
        
        return combined_data
    
    def generate_historical_data(self, airport_code, days=30):
        """Generate historical weather data for training"""
        data = []
        base_time = datetime.now() - timedelta(days=days)
        
        for i in range(days * 24):  # Hourly data
            timestamp = base_time + timedelta(hours=i)
            
            # Simulate realistic weather patterns
            np.random.seed(hash(airport_code + str(i)) % 2**32)
            
            # Temperature with daily cycle
            hour = timestamp.hour
            daily_temp = 20 + 10 * np.sin(2 * np.pi * hour / 24)
            temp = daily_temp + np.random.normal(0, 3)
            
            data.append({
                'timestamp': timestamp,
                'temperature': temp,
                'dewpoint': temp - np.random.uniform(2, 8),
                'pressure': 1013.25 + np.random.normal(0, 5),
                'wind_speed': np.random.exponential(5),
                'wind_direction': np.random.uniform(0, 360),
                'visibility': np.random.uniform(5, 15),
                'ceiling': np.random.uniform(1000, 10000),
                'hour': hour,
                'day_of_year': timestamp.timetuple().tm_yday,
                'month': timestamp.month
            })
        
        return pd.DataFrame(data)

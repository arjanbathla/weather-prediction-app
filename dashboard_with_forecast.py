"""
Enhanced Interactive Dashboard with Multi-Day Forecast
====================================================

Provides visual analytics and evaluation dashboards including multi-day
weather forecasting capabilities.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class WeatherDashboard:
    """Interactive dashboard for weather prediction visualization with multi-day forecast"""
    
    def __init__(self):
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Setup dashboard layout with multi-day forecast"""
        self.app.layout = dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("Weather Prediction Dashboard", className="text-center mb-4"),
                    html.P("Airport Weather Forecasting with Machine Learning", 
                          className="text-center text-muted mb-4")
                ])
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Airport Selection"),
                        dbc.CardBody([
                            dcc.Dropdown(
                                id='airport-dropdown',
                                options=[
                                    {'label': 'JFK - John F. Kennedy International', 'value': 'KJFK'},
                                    {'label': 'LAX - Los Angeles International', 'value': 'KLAX'},
                                    {'label': 'ORD - Chicago O\'Hare International', 'value': 'KORD'},
                                    {'label': 'DFW - Dallas/Fort Worth International', 'value': 'KDFW'},
                                    {'label': 'ATL - Hartsfield-Jackson Atlanta International', 'value': 'KATL'},
                                    {'label': 'LAS - McCarran International', 'value': 'KLAS'},
                                    {'label': 'PHX - Phoenix Sky Harbor International', 'value': 'KPHX'},
                                    {'label': 'SEA - Seattle-Tacoma International', 'value': 'KSEA'}
                                ],
                                value='KJFK'
                            ),
                            dbc.Button("Generate Prediction", id="predict-btn", 
                                     color="primary", className="mt-3"),
                            dbc.Button("Generate 7-Day Forecast", id="forecast-btn", 
                                     color="success", className="mt-2")
                        ])
                    ])
                ], width=4),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Current Weather"),
                        dbc.CardBody(id="current-weather")
                    ])
                ], width=8)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("7-Day Weather Forecast"),
                        dbc.CardBody([
                            dcc.Graph(id="forecast-chart")
                        ])
                    ])
                ], width=12)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Model Performance Comparison"),
                        dbc.CardBody([
                            dcc.Graph(id="model-comparison-chart")
                        ])
                    ])
                ], width=6),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Feature Importance"),
                        dbc.CardBody([
                            dcc.Graph(id="feature-importance-chart")
                        ])
                    ])
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Weather Predictions vs Actual"),
                        dbc.CardBody([
                            dcc.Graph(id="prediction-chart")
                        ])
                    ])
                ])
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Model Performance Metrics"),
                        dbc.CardBody([
                            dash_table.DataTable(
                                id="metrics-table",
                                columns=[
                                    {"name": "Model", "id": "model"},
                                    {"name": "RMSE", "id": "rmse", "type": "numeric", "format": {"specifier": ".3f"}},
                                    {"name": "R² Score", "id": "r2", "type": "numeric", "format": {"specifier": ".3f"}},
                                    {"name": "MAE", "id": "mae", "type": "numeric", "format": {"specifier": ".3f"}}
                                ],
                                style_cell={'textAlign': 'center'},
                                style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'}
                            )
                        ])
                    ])
                ])
            ], className="mt-4")
        ], fluid=True)
    
    def setup_callbacks(self):
        """Setup dashboard callbacks"""
        @self.app.callback(
            [Output('current-weather', 'children'),
             Output('model-comparison-chart', 'figure'),
             Output('feature-importance-chart', 'figure'),
             Output('prediction-chart', 'figure'),
             Output('metrics-table', 'data')],
            [Input('predict-btn', 'n_clicks')],
            [dash.dependencies.State('airport-dropdown', 'value')]
        )
        def update_dashboard(n_clicks, airport_code):
            if n_clicks is None:
                return "", {}, {}, {}, []
            
            # Import here to avoid circular imports
            from data_collector import WeatherDataCollector
            from ml_models import WeatherPredictor
            
            # Initialize components
            collector = WeatherDataCollector()
            predictor = WeatherPredictor()
            
            # Collect data
            weather_data = collector.collect_weather_data(airport_code)
            
            # Generate historical data for training
            historical_data = collector.generate_historical_data(airport_code)
            
            # Prepare features and target
            features = predictor.prepare_features(historical_data.copy())
            target = historical_data['temperature']  # Predict temperature
            
            # Split data
            from sklearn.model_selection import train_test_split
            X_train, X_val, y_train, y_val = train_test_split(
                features, target, test_size=0.2, random_state=42
            )
            
            # Train models
            model_results = predictor.train_models(X_train, y_train, X_val, y_val)
            
            # Create visualizations
            current_weather = self.create_current_weather_card(weather_data)
            model_comparison = self.create_model_comparison_chart(model_results)
            feature_importance = self.create_feature_importance_chart(predictor.feature_importance, features.columns)
            prediction_chart = self.create_prediction_chart(y_val, model_results)
            metrics_table = self.create_metrics_table(model_results)
            
            return current_weather, model_comparison, feature_importance, prediction_chart, metrics_table
        
        @self.app.callback(
            Output('forecast-chart', 'figure'),
            [Input('forecast-btn', 'n_clicks')],
            [dash.dependencies.State('airport-dropdown', 'value')]
        )
        def update_forecast(n_clicks, airport_code):
            if n_clicks is None:
                return {}
            
            # Import here to avoid circular imports
            from data_collector import WeatherDataCollector
            from ml_models import WeatherPredictor
            
            # Initialize components
            collector = WeatherDataCollector()
            predictor = WeatherPredictor()
            
            # Generate forecast data
            forecasts = self.generate_forecast_data(collector, predictor, airport_code, days=7)
            
            # Create forecast visualization
            return self.create_forecast_chart(forecasts, airport_code)
    
    def generate_forecast_data(self, collector, predictor, airport_code, days=7):
        """Generate forecast data for the next few days"""
        # Generate historical data for training
        historical_data = collector.generate_historical_data(airport_code, days=30)
        
        # Prepare features and train models
        features = predictor.prepare_features(historical_data.copy())
        target = historical_data['temperature']
        
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            features, target, test_size=0.2, random_state=42
        )
        
        # Train models
        model_results = predictor.train_models(X_train, y_train, X_val, y_val)
        
        # Generate forecast data for next few days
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
        
        # Make predictions for each day
        forecasts = []
        for i, day_data in enumerate(forecast_data):
            day_features = predictor.prepare_features(day_data.copy())
            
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
        
        return forecasts
    
    def create_forecast_chart(self, forecasts, airport_code):
        """Create multi-day forecast visualization"""
        # Extract data for plotting
        days = [f"Day {f['day']}" for f in forecasts]
        temperatures = [f['temperature'] for f in forecasts]
        dates = [f['date'].strftime('%m/%d') for f in forecasts]
        
        # Create the main temperature forecast chart
        fig = go.Figure()
        
        # Add temperature line
        fig.add_trace(go.Scatter(
            x=days,
            y=temperatures,
            mode='lines+markers',
            name='Temperature',
            line=dict(color='#2E86AB', width=3),
            marker=dict(size=8, color='#2E86AB')
        ))
        
        # Add temperature values on points
        for i, (day, temp) in enumerate(zip(days, temperatures)):
            fig.add_annotation(
                x=day,
                y=temp,
                text=f'{temp:.1f}°C',
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=2,
                arrowcolor='#2E86AB',
                ax=0,
                ay=-30,
                font=dict(size=12, color='#2E86AB', family='Arial Black')
            )
        
        # Update layout
        fig.update_layout(
            title=f'7-Day Weather Forecast - {airport_code}',
            xaxis_title='Day',
            yaxis_title='Temperature (°C)',
            height=500,
            showlegend=True,
            template='plotly_white',
            xaxis=dict(tickmode='array', tickvals=days, ticktext=dates),
            yaxis=dict(gridcolor='lightgray', gridwidth=1),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        return fig
    
    def create_current_weather_card(self, weather_data):
        """Create current weather display card"""
        return dbc.Row([
            dbc.Col([
                html.H4(f"{weather_data['airport_name']} ({weather_data['airport_code']})"),
                html.P(f"Temperature: {weather_data['temperature']:.1f}°C"),
                html.P(f"Pressure: {weather_data['pressure']:.1f} hPa"),
                html.P(f"Wind: {weather_data['wind_speed']:.1f} kt from {weather_data['wind_direction']:.0f}°"),
                html.P(f"Visibility: {weather_data['visibility']:.1f} mi"),
                html.P(f"Ceiling: {weather_data['ceiling']:.0f} ft")
            ])
        ])
    
    def create_model_comparison_chart(self, model_results):
        """Create model performance comparison chart"""
        models = list(model_results.keys())
        rmse_scores = [model_results[model]['rmse'] for model in models]
        r2_scores = [model_results[model]['r2'] for model in models]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('RMSE Comparison', 'R² Score Comparison'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        fig.add_trace(
            go.Bar(x=models, y=rmse_scores, name='RMSE', marker_color='lightblue'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(x=models, y=r2_scores, name='R² Score', marker_color='lightgreen'),
            row=1, col=2
        )
        
        fig.update_layout(
            title="Model Performance Comparison",
            showlegend=False,
            height=400
        )
        
        return fig
    
    def create_feature_importance_chart(self, feature_importance, feature_names):
        """Create feature importance chart"""
        if not feature_importance:
            return {}
        
        # Use Random Forest feature importance as example
        if 'Random Forest' in feature_importance:
            importance = feature_importance['Random Forest']
            fig = go.Figure(data=[
                go.Bar(x=feature_names, y=importance, marker_color='lightcoral')
            ])
            fig.update_layout(
                title="Feature Importance (Random Forest)",
                xaxis_title="Features",
                yaxis_title="Importance",
                height=400
            )
            return fig
        
        return {}
    
    def create_prediction_chart(self, y_val, model_results):
        """Create prediction vs actual comparison chart"""
        fig = go.Figure()
        
        # Add actual values
        fig.add_trace(go.Scatter(
            y=y_val.values,
            mode='lines+markers',
            name='Actual',
            line=dict(color='blue')
        ))
        
        # Add predictions from each model
        for model_name, results in model_results.items():
            fig.add_trace(go.Scatter(
                y=results['predictions'],
                mode='lines+markers',
                name=f'{model_name} Prediction',
                line=dict(dash='dash')
            ))
        
        fig.update_layout(
            title="Weather Predictions vs Actual Values",
            xaxis_title="Sample Index",
            yaxis_title="Temperature (°C)",
            height=400
        )
        
        return fig
    
    def create_metrics_table(self, model_results):
        """Create metrics table data"""
        table_data = []
        for model_name, results in model_results.items():
            table_data.append({
                'model': model_name,
                'rmse': results['rmse'],
                'r2': results['r2'],
                'mae': results['mae']
            })
        return table_data
    
    def run(self, debug=True, port=8050):
        """Run the dashboard"""
        # For Dash 3.x, use the new API
        if hasattr(self.app, 'run'):
            self.app.run(debug=debug, port=port)
        else:
            # Fallback for older versions
            self.app.run_server(debug=debug, port=port)

if __name__ == "__main__":
    dashboard = WeatherDashboard()
    dashboard.run(debug=True, port=8050)

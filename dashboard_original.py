"""
Interactive Dashboard for Weather Prediction
===========================================

Provides visual analytics and evaluation dashboards to compare predicted vs actual
airport weather conditions, enhancing interpretability for non-technical stakeholders.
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
    """Interactive dashboard for weather prediction visualization"""
    
    def __init__(self):
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Setup dashboard layout"""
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
                                     color="primary", className="mt-3")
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

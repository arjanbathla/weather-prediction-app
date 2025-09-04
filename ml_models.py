"""
Machine Learning Models for Weather Prediction
==============================================

Implements multiple ML models with hyperparameter tuning and cross-validation
for accurate weather prediction at airports.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
# import optuna
import warnings
warnings.filterwarnings('ignore')

class WeatherPredictor:
    """Machine Learning models for weather prediction"""
    
    def __init__(self):
        self.models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42)
        }
        self.scaler = StandardScaler()
        self.trained_models = {}
        self.feature_importance = {}
        self.model_scores = {}
        self.label_encoders = {}
    
    def prepare_features(self, data):
        """Prepare features for ML models"""
        # Create time-based features
        data['hour'] = data['timestamp'].dt.hour
        data['day_of_year'] = data['timestamp'].dt.dayofyear
        data['month'] = data['timestamp'].dt.month
        
        # Weather features - only numeric ones
        numeric_features = [
            'temperature', 'dewpoint', 'pressure', 'wind_speed', 'wind_direction',
            'visibility', 'ceiling', 'hour', 'day_of_year', 'month'
        ]
        
        # Add OpenWeather numeric features if available
        ow_numeric_features = [col for col in data.columns if col.startswith('ow_') and col not in ['ow_weather_main', 'ow_timestamp']]
        numeric_features.extend(ow_numeric_features)
        
        # Handle categorical features
        categorical_features = ['weather', 'ow_weather_main']
        for cat_feature in categorical_features:
            if cat_feature in data.columns:
                # Create dummy variables for categorical features
                if cat_feature not in self.label_encoders:
                    self.label_encoders[cat_feature] = LabelEncoder()
                    # Fit on all unique values in the data
                    unique_values = data[cat_feature].dropna().unique()
                    self.label_encoders[cat_feature].fit(unique_values)
                
                # Transform the categorical feature
                data[f'{cat_feature}_encoded'] = data[cat_feature].fillna('Unknown')
                data[f'{cat_feature}_encoded'] = self.label_encoders[cat_feature].transform(data[f'{cat_feature}_encoded'])
                numeric_features.append(f'{cat_feature}_encoded')
        
        # Select only numeric features that exist in the data
        available_features = [f for f in numeric_features if f in data.columns]
        
        # Handle missing values for numeric features only
        data[available_features] = data[available_features].fillna(data[available_features].mean())
        
        return data[available_features]
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train all models with hyperparameter tuning"""
        results = {}
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            if name == 'Linear Regression':
                # Simple training for linear regression
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                
            elif name == 'Random Forest':
                # Hyperparameter tuning for Random Forest
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10]
                }
                grid_search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
                grid_search.fit(X_train, y_train)
                model = grid_search.best_estimator_
                y_pred = model.predict(X_val)
                
            elif name == 'Gradient Boosting':
                # Hyperparameter tuning for Gradient Boosting
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
                grid_search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
                grid_search.fit(X_train, y_train)
                model = grid_search.best_estimator_
                y_pred = model.predict(X_val)
            
            # Calculate metrics
            mse = mean_squared_error(y_val, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_val, y_pred)
            mae = mean_absolute_error(y_val, y_pred)
            
            results[name] = {
                'model': model,
                'mse': mse,
                'rmse': rmse,
                'r2': r2,
                'mae': mae,
                'predictions': y_pred
            }
            
            # Store feature importance for tree-based models
            if hasattr(model, 'feature_importances_'):
                self.feature_importance[name] = model.feature_importances_
            
            print(f"{name} - RMSE: {rmse:.3f}, R²: {r2:.3f}")
        
        self.trained_models = results
        return results
    
    def predict_weather(self, features, model_name=None):
        """Make weather predictions"""
        if model_name and model_name in self.trained_models:
            model = self.trained_models[model_name]['model']
            return model.predict(features)
        else:
            # Use best model based on R² score
            best_model_name = max(self.trained_models.keys(), 
                                key=lambda x: self.trained_models[x]['r2'])
            model = self.trained_models[best_model_name]['model']
            return model.predict(features)
    
    def cross_validate_models(self, X, y, cv=5):
        """Perform cross-validation on all models"""
        cv_results = {}
        
        for name, model in self.models.items():
            print(f"Cross-validating {name}...")
            
            # Perform cross-validation
            cv_scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores)
            cv_r2 = cross_val_score(model, X, y, cv=cv, scoring='r2')
            
            cv_results[name] = {
                'rmse_mean': cv_rmse.mean(),
                'rmse_std': cv_rmse.std(),
                'r2_mean': cv_r2.mean(),
                'r2_std': cv_r2.std()
            }
            
            print(f"{name} - CV RMSE: {cv_rmse.mean():.3f} (+/- {cv_rmse.std() * 2:.3f})")
            print(f"{name} - CV R²: {cv_r2.mean():.3f} (+/- {cv_r2.std() * 2:.3f})")
        
        return cv_results
    
    def save_model(self, model_name, filepath):
        """Save trained model to file"""
        if model_name in self.trained_models:
            joblib.dump(self.trained_models[model_name]['model'], filepath)
            print(f"Model {model_name} saved to {filepath}")
        else:
            print(f"Model {model_name} not found in trained models")
    
    def load_model(self, model_name, filepath):
        """Load trained model from file"""
        try:
            model = joblib.load(filepath)
            self.trained_models[model_name] = {'model': model}
            print(f"Model {model_name} loaded from {filepath}")
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")

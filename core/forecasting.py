"""
BizIntel.AI - Forecasting Engine
Multi-variate forecasting for business metrics
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

logger = logging.getLogger(__name__)


class ForecastingEngine:
    """
    Advanced forecasting engine for business metrics using multiple ML models
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.scalers = {}
        self.model_configs = {
            "prophet": {
                "changepoint_prior_scale": 0.05,
                "seasonality_prior_scale": 10.0,
                "holidays_prior_scale": 10.0,
                "seasonality_mode": "multiplicative"
            },
            "random_forest": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42
            }
        }
    
    async def initialize(self):
        """Initialize the forecasting engine"""
        self.logger.info("Initializing Forecasting Engine...")
        
        # Create models directory if it doesn't exist
        os.makedirs("models/forecasting", exist_ok=True)
        
        # Load pre-trained models if they exist
        await self._load_models()
        
        self.logger.info("Forecasting Engine initialized successfully")
    
    async def _load_models(self):
        """Load pre-trained forecasting models"""
        try:
            model_path = "models/forecasting"
            
            # Load Prophet models for different metrics
            prophet_models = ["revenue", "sales", "marketing_spend", "conversion_rate"]
            for metric in prophet_models:
                model_file = f"{model_path}/prophet_{metric}.joblib"
                if os.path.exists(model_file):
                    self.models[f"prophet_{metric}"] = joblib.load(model_file)
                    self.logger.info(f"Loaded Prophet model for {metric}")
            
            # Load Random Forest models
            rf_models = ["customer_acquisition", "churn_rate", "operational_efficiency"]
            for metric in rf_models:
                model_file = f"{model_path}/rf_{metric}.joblib"
                scaler_file = f"{model_path}/scaler_{metric}.joblib"
                
                if os.path.exists(model_file) and os.path.exists(scaler_file):
                    self.models[f"rf_{metric}"] = joblib.load(model_file)
                    self.scalers[f"rf_{metric}"] = joblib.load(scaler_file)
                    self.logger.info(f"Loaded Random Forest model for {metric}")
        
        except Exception as e:
            self.logger.warning(f"Could not load pre-trained models: {e}")
    
    async def forecast(
        self,
        metric: str,
        business_unit: str,
        data: Optional[pd.DataFrame] = None,
        forecast_period: str = "90d",
        include_confidence_intervals: bool = True
    ) -> Dict[str, Any]:
        """
        Generate forecast for a specific business metric
        
        Args:
            metric: The metric to forecast (e.g., "revenue", "sales", "cac")
            business_unit: Business unit context
            data: Historical data for the metric
            forecast_period: Forecast period (e.g., "30d", "90d", "1y")
            include_confidence_intervals: Whether to include confidence intervals
            
        Returns:
            Dictionary containing forecast results
        """
        try:
            self.logger.info(f"Generating forecast for {metric} in {business_unit}")
            
            # Parse forecast period
            periods = self._parse_forecast_period(forecast_period)
            
            # Prepare data
            if data is None:
                data = await self._generate_sample_data(metric, business_unit)
            
            # Select appropriate model
            model_type = self._select_model_type(metric, business_unit)
            
            # Generate forecast
            if model_type == "prophet":
                forecast_result = await self._prophet_forecast(
                    data, metric, periods, include_confidence_intervals
                )
            elif model_type == "random_forest":
                forecast_result = await self._random_forest_forecast(
                    data, metric, periods, include_confidence_intervals
                )
            else:
                forecast_result = await self._simple_forecast(
                    data, metric, periods, include_confidence_intervals
                )
            
            # Add metadata
            forecast_result.update({
                "metric": metric,
                "business_unit": business_unit,
                "forecast_period": forecast_period,
                "model_type": model_type,
                "generated_at": datetime.now().isoformat()
            })
            
            self.logger.info(f"Forecast generated successfully for {metric}")
            return forecast_result
            
        except Exception as e:
            self.logger.error(f"Error generating forecast for {metric}: {e}")
            raise
    
    async def _prophet_forecast(
        self,
        data: pd.DataFrame,
        metric: str,
        periods: int,
        include_confidence_intervals: bool
    ) -> Dict[str, Any]:
        """Generate forecast using Facebook Prophet"""
        try:
            # Prepare data for Prophet
            prophet_data = data.copy()
            prophet_data.columns = ["ds", "y"]  # Prophet requires "ds" and "y" columns
            
            # Create and fit Prophet model
            model = Prophet(**self.model_configs["prophet"])
            
            # Add custom seasonality if needed
            if metric in ["revenue", "sales"]:
                model.add_seasonality(
                    name="monthly", 
                    period=30.5, 
                    fourier_order=5
                )
                model.add_seasonality(
                    name="quarterly", 
                    period=91.25, 
                    fourier_order=8
                )
            
            # Fit the model
            model.fit(prophet_data)
            
            # Generate future dates
            future = model.make_future_dataframe(periods=periods)
            
            # Make prediction
            forecast = model.predict(future)
            
            # Extract forecast results
            forecast_result = {
                "forecast_values": forecast["yhat"].tail(periods).tolist(),
                "lower_bound": forecast["yhat_lower"].tail(periods).tolist() if include_confidence_intervals else None,
                "upper_bound": forecast["yhat_upper"].tail(periods).tolist() if include_confidence_intervals else None,
                "trend": forecast["trend"].tail(periods).tolist(),
                "seasonal": forecast["yearly"].tail(periods).tolist() if "yearly" in forecast.columns else None,
                "confidence_level": 0.95
            }
            
            # Save model for future use
            model_key = f"prophet_{metric}"
            self.models[model_key] = model
            joblib.dump(model, f"models/forecasting/{model_key}.joblib")
            
            return forecast_result
            
        except Exception as e:
            self.logger.error(f"Error in Prophet forecast: {e}")
            raise
    
    async def _random_forest_forecast(
        self,
        data: pd.DataFrame,
        metric: str,
        periods: int,
        include_confidence_intervals: bool
    ) -> Dict[str, Any]:
        """Generate forecast using Random Forest"""
        try:
            # Prepare features for Random Forest
            data_with_features = self._create_features(data)
            
            # Split data
            train_size = int(len(data_with_features) * 0.8)
            train_data = data_with_features[:train_size]
            test_data = data_with_features[train_size:]
            
            # Prepare features and target
            feature_columns = [col for col in data_with_features.columns if col not in ["value", "date"]]
            X_train = train_data[feature_columns]
            y_train = train_data["value"]
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            
            # Train model
            model = RandomForestRegressor(**self.model_configs["random_forest"])
            model.fit(X_train_scaled, y_train)
            
            # Generate future features
            future_features = self._generate_future_features(data, periods)
            future_features_scaled = scaler.transform(future_features)
            
            # Make predictions
            predictions = model.predict(future_features_scaled)
            
            # Calculate confidence intervals using ensemble predictions
            if include_confidence_intervals:
                predictions_list = []
                for _ in range(100):  # Bootstrap predictions
                    sample_indices = np.random.choice(len(X_train_scaled), len(X_train_scaled), replace=True)
                    sample_model = RandomForestRegressor(**self.model_configs["random_forest"])
                    sample_model.fit(X_train_scaled[sample_indices], y_train.iloc[sample_indices])
                    sample_predictions = sample_model.predict(future_features_scaled)
                    predictions_list.append(sample_predictions)
                
                predictions_array = np.array(predictions_list)
                lower_bound = np.percentile(predictions_array, 2.5, axis=0)
                upper_bound = np.percentile(predictions_array, 97.5, axis=0)
            else:
                lower_bound = None
                upper_bound = None
            
            forecast_result = {
                "forecast_values": predictions.tolist(),
                "lower_bound": lower_bound.tolist() if lower_bound is not None else None,
                "upper_bound": upper_bound.tolist() if upper_bound is not None else None,
                "feature_importance": dict(zip(feature_columns, model.feature_importances_)),
                "confidence_level": 0.95
            }
            
            # Save model and scaler
            model_key = f"rf_{metric}"
            self.models[model_key] = model
            self.scalers[model_key] = scaler
            joblib.dump(model, f"models/forecasting/{model_key}.joblib")
            joblib.dump(scaler, f"models/forecasting/scaler_{metric}.joblib")
            
            return forecast_result
            
        except Exception as e:
            self.logger.error(f"Error in Random Forest forecast: {e}")
            raise
    
    async def _simple_forecast(
        self,
        data: pd.DataFrame,
        metric: str,
        periods: int,
        include_confidence_intervals: bool
    ) -> Dict[str, Any]:
        """Generate simple forecast using moving averages and trend analysis"""
        try:
            values = data["value"].values
            
            # Calculate trend
            x = np.arange(len(values))
            trend_coef = np.polyfit(x, values, 1)
            trend = trend_coef[0] * x + trend_coef[1]
            
            # Calculate moving average
            window = min(7, len(values) // 4)
            ma = pd.Series(values).rolling(window=window).mean().fillna(method='bfill')
            
            # Generate future predictions
            future_trend = trend_coef[0] * np.arange(len(values), len(values) + periods) + trend_coef[1]
            future_ma = np.full(periods, ma.iloc[-1])  # Use last moving average value
            
            # Combine trend and moving average
            forecast_values = (future_trend + future_ma) / 2
            
            # Calculate simple confidence intervals
            if include_confidence_intervals:
                std_dev = np.std(values)
                lower_bound = forecast_values - 1.96 * std_dev
                upper_bound = forecast_values + 1.96 * std_dev
            else:
                lower_bound = None
                upper_bound = None
            
            return {
                "forecast_values": forecast_values.tolist(),
                "lower_bound": lower_bound.tolist() if lower_bound is not None else None,
                "upper_bound": upper_bound.tolist() if upper_bound is not None else None,
                "trend_coefficient": trend_coef[0],
                "confidence_level": 0.95
            }
            
        except Exception as e:
            self.logger.error(f"Error in simple forecast: {e}")
            raise
    
    def _select_model_type(self, metric: str, business_unit: str) -> str:
        """Select appropriate forecasting model type"""
        # Prophet for time series with seasonality
        prophet_metrics = ["revenue", "sales", "marketing_spend", "conversion_rate", "website_traffic"]
        
        # Random Forest for complex multi-variate scenarios
        rf_metrics = ["customer_acquisition", "churn_rate", "operational_efficiency", "customer_satisfaction"]
        
        if metric in prophet_metrics:
            return "prophet"
        elif metric in rf_metrics:
            return "random_forest"
        else:
            return "simple"
    
    def _parse_forecast_period(self, period: str) -> int:
        """Parse forecast period string to number of periods"""
        period_map = {
            "7d": 7,
            "14d": 14,
            "30d": 30,
            "60d": 60,
            "90d": 90,
            "180d": 180,
            "1y": 365
        }
        return period_map.get(period, 30)
    
    async def _generate_sample_data(self, metric: str, business_unit: str) -> pd.DataFrame:
        """Generate sample data for testing"""
        # Generate 2 years of daily data
        dates = pd.date_range(start="2022-01-01", end="2023-12-31", freq="D")
        
        if metric == "revenue":
            # Revenue with trend and seasonality
            base_value = 10000
            trend = np.linspace(0, 5000, len(dates))
            seasonality = 2000 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
            noise = np.random.normal(0, 500, len(dates))
            values = base_value + trend + seasonality + noise
        elif metric == "sales":
            # Sales with weekly patterns
            base_value = 100
            trend = np.linspace(0, 50, len(dates))
            weekly_pattern = 20 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
            noise = np.random.normal(0, 10, len(dates))
            values = base_value + trend + weekly_pattern + noise
        elif metric == "cac":
            # Customer Acquisition Cost with some volatility
            base_value = 150
            trend = np.linspace(0, -20, len(dates))
            volatility = np.random.normal(0, 15, len(dates))
            values = base_value + trend + volatility
        else:
            # Generic metric
            base_value = 1000
            trend = np.linspace(0, 200, len(dates))
            noise = np.random.normal(0, 50, len(dates))
            values = base_value + trend + noise
        
        return pd.DataFrame({
            "date": dates,
            "value": values
        })
    
    def _create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create features for machine learning models"""
        df = data.copy()
        
        # Time-based features
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["day"] = df["date"].dt.day
        df["day_of_week"] = df["date"].dt.dayofweek
        df["quarter"] = df["date"].dt.quarter
        
        # Lag features
        df["lag_1"] = df["value"].shift(1)
        df["lag_7"] = df["value"].shift(7)
        df["lag_30"] = df["value"].shift(30)
        
        # Rolling statistics
        df["rolling_mean_7"] = df["value"].rolling(window=7).mean()
        df["rolling_std_7"] = df["value"].rolling(window=7).std()
        df["rolling_mean_30"] = df["value"].rolling(window=30).mean()
        
        # Trend features
        df["trend"] = np.arange(len(df))
        
        # Remove NaN values
        df = df.dropna()
        
        return df
    
    def _generate_future_features(self, data: pd.DataFrame, periods: int) -> pd.DataFrame:
        """Generate features for future periods"""
        last_date = data["date"].max()
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=periods, freq="D")
        
        future_df = pd.DataFrame({"date": future_dates})
        
        # Add time-based features
        future_df["year"] = future_df["date"].dt.year
        future_df["month"] = future_df["date"].dt.month
        future_df["day"] = future_df["date"].dt.day
        future_df["day_of_week"] = future_df["date"].dt.dayofweek
        future_df["quarter"] = future_df["date"].dt.quarter
        
        # Add trend feature
        future_df["trend"] = np.arange(len(data), len(data) + periods)
        
        # Add lag features (using last known values)
        future_df["lag_1"] = data["value"].iloc[-1]
        future_df["lag_7"] = data["value"].iloc[-7] if len(data) >= 7 else data["value"].iloc[-1]
        future_df["lag_30"] = data["value"].iloc[-30] if len(data) >= 30 else data["value"].iloc[-1]
        
        # Add rolling statistics (using last known values)
        rolling_mean_7 = data["value"].rolling(window=7).mean().iloc[-1]
        rolling_std_7 = data["value"].rolling(window=7).std().iloc[-1]
        rolling_mean_30 = data["value"].rolling(window=30).mean().iloc[-1]
        
        future_df["rolling_mean_7"] = rolling_mean_7
        future_df["rolling_std_7"] = rolling_std_7
        future_df["rolling_mean_30"] = rolling_mean_30
        
        return future_df
    
    async def get_model_performance(self, metric: str) -> Dict[str, Any]:
        """Get performance metrics for a specific model"""
        try:
            # This would calculate actual model performance metrics
            # For now, return placeholder metrics
            return {
                "metric": metric,
                "mae": 0.15,  # Mean Absolute Error
                "rmse": 0.22,  # Root Mean Square Error
                "mape": 0.08,  # Mean Absolute Percentage Error
                "r2_score": 0.85,  # R-squared score
                "last_updated": datetime.now().isoformat()
            }
        except Exception as e:
            self.logger.error(f"Error getting model performance: {e}")
            raise
    
    async def retrain_model(self, metric: str, new_data: pd.DataFrame):
        """Retrain forecasting model with new data"""
        try:
            self.logger.info(f"Retraining model for {metric}")
            
            # Remove old model
            model_key = f"prophet_{metric}" if metric in ["revenue", "sales"] else f"rf_{metric}"
            if model_key in self.models:
                del self.models[model_key]
            
            # Retrain with new data
            await self.forecast(metric, "general", new_data)
            
            self.logger.info(f"Model retrained successfully for {metric}")
            
        except Exception as e:
            self.logger.error(f"Error retraining model: {e}")
            raise 
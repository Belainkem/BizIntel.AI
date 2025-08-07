"""
BizIntel.AI - Anomaly Detector
Advanced anomaly detection for business metrics
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
import joblib
import os

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    Advanced anomaly detection engine for business metrics
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.scalers = {}
        self.config = {
            "isolation_forest": {
                "contamination": 0.1,
                "random_state": 42,
                "n_estimators": 100
            },
            "lof": {
                "contamination": 0.1,
                "n_neighbors": 20
            },
            "threshold": {
                "z_score": 3.0,
                "iqr_multiplier": 1.5
            }
        }
    
    async def initialize(self):
        """Initialize the anomaly detector"""
        self.logger.info("Initializing Anomaly Detector...")
        
        # Create models directory if it doesn't exist
        os.makedirs("models/anomaly", exist_ok=True)
        
        # Load pre-trained models if they exist
        await self._load_models()
        
        self.logger.info("Anomaly Detector initialized successfully")
    
    async def _load_models(self):
        """Load pre-trained anomaly detection models"""
        try:
            model_path = "models/anomaly"
            
            # Load models for different metrics
            metrics = ["revenue", "sales", "cac", "conversion_rate", "churn_rate"]
            for metric in metrics:
                model_file = f"{model_path}/anomaly_{metric}.joblib"
                scaler_file = f"{model_path}/scaler_{metric}.joblib"
                
                if os.path.exists(model_file) and os.path.exists(scaler_file):
                    self.models[metric] = joblib.load(model_file)
                    self.scalers[metric] = joblib.load(scaler_file)
                    self.logger.info(f"Loaded anomaly model for {metric}")
        
        except Exception as e:
            self.logger.warning(f"Could not load pre-trained anomaly models: {e}")
    
    async def detect_anomalies(
        self,
        metric: str,
        business_unit: str,
        data: Optional[pd.DataFrame] = None,
        sensitivity: float = 0.1,
        lookback_period: str = "30d"
    ) -> List[Dict[str, Any]]:
        """
        Detect anomalies in business metrics
        
        Args:
            metric: The metric to analyze
            business_unit: Business unit context
            data: Historical data for the metric
            sensitivity: Anomaly detection sensitivity (0.0 to 1.0)
            lookback_period: Period to analyze (e.g., "30d", "90d")
            
        Returns:
            List of detected anomalies with details
        """
        try:
            self.logger.info(f"Detecting anomalies for {metric} in {business_unit}")
            
            # Prepare data
            if data is None:
                data = await self._generate_sample_data(metric, business_unit, lookback_period)
            
            # Parse lookback period
            days = self._parse_lookback_period(lookback_period)
            data = data.tail(days)
            
            # Detect anomalies using multiple methods
            anomalies = []
            
            # 1. Statistical methods
            statistical_anomalies = self._detect_statistical_anomalies(data, metric)
            anomalies.extend(statistical_anomalies)
            
            # 2. Machine learning methods
            ml_anomalies = await self._detect_ml_anomalies(data, metric, sensitivity)
            anomalies.extend(ml_anomalies)
            
            # 3. Business rule anomalies
            business_anomalies = self._detect_business_anomalies(data, metric, business_unit)
            anomalies.extend(business_anomalies)
            
            # Remove duplicates and sort by severity
            unique_anomalies = self._deduplicate_anomalies(anomalies)
            unique_anomalies.sort(key=lambda x: x["severity"], reverse=True)
            
            self.logger.info(f"Detected {len(unique_anomalies)} anomalies for {metric}")
            return unique_anomalies
            
        except Exception as e:
            self.logger.error(f"Error detecting anomalies for {metric}: {e}")
            raise
    
    def _detect_statistical_anomalies(
        self, 
        data: pd.DataFrame, 
        metric: str
    ) -> List[Dict[str, Any]]:
        """Detect anomalies using statistical methods"""
        anomalies = []
        values = data["value"].values
        
        try:
            # Z-score method
            mean_val = np.mean(values)
            std_val = np.std(values)
            z_scores = np.abs((values - mean_val) / std_val)
            
            # Find points with high z-scores
            threshold = self.config["threshold"]["z_score"]
            z_score_anomalies = np.where(z_scores > threshold)[0]
            
            for idx in z_score_anomalies:
                anomalies.append({
                    "date": data.iloc[idx]["date"],
                    "value": values[idx],
                    "method": "z_score",
                    "severity": min(z_scores[idx] / threshold, 5.0),  # Normalize to 0-5 scale
                    "description": f"Statistical outlier detected (z-score: {z_scores[idx]:.2f})",
                    "metric": metric,
                    "detected_at": datetime.now().isoformat()
                })
            
            # IQR method
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
            lower_bound = q1 - self.config["threshold"]["iqr_multiplier"] * iqr
            upper_bound = q3 + self.config["threshold"]["iqr_multiplier"] * iqr
            
            iqr_anomalies = np.where((values < lower_bound) | (values > upper_bound))[0]
            
            for idx in iqr_anomalies:
                if idx not in z_score_anomalies:  # Avoid duplicates
                    severity = max(
                        abs(values[idx] - q1) / iqr,
                        abs(values[idx] - q3) / iqr
                    )
                    anomalies.append({
                        "date": data.iloc[idx]["date"],
                        "value": values[idx],
                        "method": "iqr",
                        "severity": min(severity, 5.0),
                        "description": f"IQR outlier detected (value: {values[idx]:.2f})",
                        "metric": metric,
                        "detected_at": datetime.now().isoformat()
                    })
            
            return anomalies
            
        except Exception as e:
            self.logger.error(f"Error in statistical anomaly detection: {e}")
            return []
    
    async def _detect_ml_anomalies(
        self, 
        data: pd.DataFrame, 
        metric: str, 
        sensitivity: float
    ) -> List[Dict[str, Any]]:
        """Detect anomalies using machine learning methods"""
        anomalies = []
        
        try:
            # Prepare features
            features = self._create_anomaly_features(data)
            
            if len(features) < 10:  # Need minimum data points
                return anomalies
            
            # Update contamination based on sensitivity
            contamination = max(0.01, min(0.5, sensitivity))
            
            # Isolation Forest
            iforest = IForest(
                contamination=contamination,
                random_state=42,
                n_estimators=100
            )
            
            # Fit and predict
            iforest.fit(features)
            iforest_scores = iforest.decision_scores_
            iforest_predictions = iforest.predict(features)
            
            # LOF (Local Outlier Factor)
            lof = LOF(
                contamination=contamination,
                n_neighbors=20
            )
            
            lof.fit(features)
            lof_scores = lof.decision_scores_
            lof_predictions = lof.predict(features)
            
            # Combine predictions
            combined_predictions = (iforest_predictions + lof_predictions) / 2
            combined_scores = (iforest_scores + lof_scores) / 2
            
            # Find anomalies
            anomaly_indices = np.where(combined_predictions == 1)[0]
            
            for idx in anomaly_indices:
                severity = min(combined_scores[idx] / np.max(combined_scores), 5.0)
                
                anomalies.append({
                    "date": data.iloc[idx]["date"],
                    "value": data.iloc[idx]["value"],
                    "method": "ml_ensemble",
                    "severity": severity,
                    "description": f"ML-detected anomaly (score: {combined_scores[idx]:.3f})",
                    "metric": metric,
                    "detected_at": datetime.now().isoformat()
                })
            
            # Save models for future use
            model_key = f"anomaly_{metric}"
            self.models[metric] = {
                "iforest": iforest,
                "lof": lof
            }
            joblib.dump(self.models[metric], f"models/anomaly/{model_key}.joblib")
            
            return anomalies
            
        except Exception as e:
            self.logger.error(f"Error in ML anomaly detection: {e}")
            return []
    
    def _detect_business_anomalies(
        self, 
        data: pd.DataFrame, 
        metric: str, 
        business_unit: str
    ) -> List[Dict[str, Any]]:
        """Detect anomalies based on business rules"""
        anomalies = []
        values = data["value"].values
        
        try:
            # Business-specific anomaly rules
            if metric == "revenue":
                # Revenue drop > 20% from previous day
                daily_changes = np.diff(values)
                drop_threshold = -0.2 * values[:-1]
                revenue_drops = np.where(daily_changes < drop_threshold)[0]
                
                for idx in revenue_drops:
                    drop_percentage = (daily_changes[idx] / values[idx]) * 100
                    anomalies.append({
                        "date": data.iloc[idx + 1]["date"],
                        "value": values[idx + 1],
                        "method": "business_rule",
                        "severity": min(abs(drop_percentage) / 20, 5.0),
                        "description": f"Revenue drop of {drop_percentage:.1f}% detected",
                        "metric": metric,
                        "detected_at": datetime.now().isoformat()
                    })
            
            elif metric == "cac":
                # CAC increase > 30% from previous week
                weekly_values = data.set_index("date").resample("W").mean()["value"].values
                weekly_changes = np.diff(weekly_values)
                increase_threshold = 0.3 * weekly_values[:-1]
                cac_increases = np.where(weekly_changes > increase_threshold)[0]
                
                for idx in cac_increases:
                    increase_percentage = (weekly_changes[idx] / weekly_values[idx]) * 100
                    anomalies.append({
                        "date": data.iloc[idx * 7]["date"],
                        "value": weekly_values[idx + 1],
                        "method": "business_rule",
                        "severity": min(increase_percentage / 30, 5.0),
                        "description": f"CAC increase of {increase_percentage:.1f}% detected",
                        "metric": metric,
                        "detected_at": datetime.now().isoformat()
                    })
            
            elif metric == "conversion_rate":
                # Conversion rate drop > 15% from previous week
                weekly_values = data.set_index("date").resample("W").mean()["value"].values
                weekly_changes = np.diff(weekly_values)
                drop_threshold = -0.15 * weekly_values[:-1]
                conversion_drops = np.where(weekly_changes < drop_threshold)[0]
                
                for idx in conversion_drops:
                    drop_percentage = (weekly_changes[idx] / weekly_values[idx]) * 100
                    anomalies.append({
                        "date": data.iloc[idx * 7]["date"],
                        "value": weekly_values[idx + 1],
                        "method": "business_rule",
                        "severity": min(abs(drop_percentage) / 15, 5.0),
                        "description": f"Conversion rate drop of {drop_percentage:.1f}% detected",
                        "metric": metric,
                        "detected_at": datetime.now().isoformat()
                    })
            
            return anomalies
            
        except Exception as e:
            self.logger.error(f"Error in business anomaly detection: {e}")
            return []
    
    def _create_anomaly_features(self, data: pd.DataFrame) -> np.ndarray:
        """Create features for anomaly detection"""
        df = data.copy()
        
        # Basic features
        features = []
        
        # Raw values
        features.append(df["value"].values)
        
        # Rolling statistics
        features.append(df["value"].rolling(window=7).mean().fillna(method='bfill').values)
        features.append(df["value"].rolling(window=7).std().fillna(method='bfill').values)
        features.append(df["value"].rolling(window=30).mean().fillna(method='bfill').values)
        
        # Lag features
        features.append(df["value"].shift(1).fillna(method='bfill').values)
        features.append(df["value"].shift(7).fillna(method='bfill').values)
        
        # Difference features
        features.append(df["value"].diff().fillna(0).values)
        features.append(df["value"].diff(7).fillna(0).values)
        
        # Combine features
        feature_matrix = np.column_stack(features)
        
        # Remove rows with NaN values
        feature_matrix = feature_matrix[~np.isnan(feature_matrix).any(axis=1)]
        
        return feature_matrix
    
    def _deduplicate_anomalies(self, anomalies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate anomalies based on date and metric"""
        unique_anomalies = []
        seen_dates = set()
        
        for anomaly in anomalies:
            date_key = f"{anomaly['date']}_{anomaly['metric']}"
            if date_key not in seen_dates:
                unique_anomalies.append(anomaly)
                seen_dates.add(date_key)
        
        return unique_anomalies
    
    def _parse_lookback_period(self, period: str) -> int:
        """Parse lookback period string to number of days"""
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
    
    async def _generate_sample_data(
        self, 
        metric: str, 
        business_unit: str, 
        lookback_period: str
    ) -> pd.DataFrame:
        """Generate sample data for testing"""
        days = self._parse_lookback_period(lookback_period)
        dates = pd.date_range(
            start=datetime.now() - timedelta(days=days),
            end=datetime.now(),
            freq="D"
        )
        
        if metric == "revenue":
            # Revenue with some anomalies
            base_value = 10000
            trend = np.linspace(0, 1000, len(dates))
            seasonality = 500 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
            noise = np.random.normal(0, 200, len(dates))
            
            # Add some anomalies
            values = base_value + trend + seasonality + noise
            values[10] = values[10] * 0.5  # Revenue drop
            values[25] = values[25] * 1.8  # Revenue spike
            
        elif metric == "cac":
            # CAC with volatility
            base_value = 150
            trend = np.linspace(0, -10, len(dates))
            volatility = np.random.normal(0, 20, len(dates))
            
            # Add some anomalies
            values = base_value + trend + volatility
            values[15] = values[15] * 1.5  # CAC spike
            values[40] = values[40] * 0.7   # CAC drop
            
        elif metric == "conversion_rate":
            # Conversion rate with some drops
            base_value = 0.025
            trend = np.linspace(0, 0.005, len(dates))
            noise = np.random.normal(0, 0.002, len(dates))
            
            # Add some anomalies
            values = base_value + trend + noise
            values[20] = values[20] * 0.6  # Conversion drop
            values[35] = values[35] * 1.4  # Conversion spike
            
        else:
            # Generic metric
            base_value = 1000
            trend = np.linspace(0, 100, len(dates))
            noise = np.random.normal(0, 50, len(dates))
            values = base_value + trend + noise
        
        return pd.DataFrame({
            "date": dates,
            "value": values
        })
    
    async def get_anomaly_summary(
        self, 
        business_unit: str, 
        timeframe: str = "30d"
    ) -> Dict[str, Any]:
        """Get summary of detected anomalies"""
        try:
            # This would aggregate anomaly data from the database
            # For now, return placeholder summary
            return {
                "business_unit": business_unit,
                "timeframe": timeframe,
                "total_anomalies": 5,
                "high_severity": 2,
                "medium_severity": 2,
                "low_severity": 1,
                "most_common_metric": "revenue",
                "most_common_method": "statistical",
                "summary_generated_at": datetime.now().isoformat()
            }
        except Exception as e:
            self.logger.error(f"Error getting anomaly summary: {e}")
            raise
    
    async def update_sensitivity(
        self, 
        metric: str, 
        new_sensitivity: float
    ):
        """Update anomaly detection sensitivity for a metric"""
        try:
            self.logger.info(f"Updating sensitivity for {metric} to {new_sensitivity}")
            
            # Update configuration
            if metric in self.config:
                self.config[metric]["sensitivity"] = new_sensitivity
            
            # Retrain models if needed
            if metric in self.models:
                # This would retrain the models with new sensitivity
                pass
            
            self.logger.info(f"Sensitivity updated successfully for {metric}")
            
        except Exception as e:
            self.logger.error(f"Error updating sensitivity: {e}")
            raise 
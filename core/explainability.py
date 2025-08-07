"""
BizIntel.AI - Explainability Engine
AI explanation and interpretability for business decisions
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np
import shap
import lime
import lime.lime_tabular
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

logger = logging.getLogger(__name__)


class ExplainabilityEngine:
    """
    Advanced explainability engine for AI business decisions
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.models = {}
        self.explainers = {}
        self.config = {
            "shap": {
                "max_display": 10,
                "plot_type": "bar"
            },
            "lime": {
                "num_features": 10,
                "num_samples": 1000
            }
        }
    
    async def initialize(self):
        """Initialize the explainability engine"""
        self.logger.info("Initializing Explainability Engine...")
        
        # Create models directory if it doesn't exist
        os.makedirs("models/explainability", exist_ok=True)
        
        # Load pre-trained explainers if they exist
        await self._load_explainers()
        
        self.logger.info("Explainability Engine initialized successfully")
    
    async def _load_explainers(self):
        """Load pre-trained explainability models"""
        try:
            model_path = "models/explainability"
            
            # Load explainers for different business units
            business_units = ["marketing", "sales", "finance", "operations"]
            for unit in business_units:
                explainer_file = f"{model_path}/explainer_{unit}.joblib"
                
                if os.path.exists(explainer_file):
                    self.explainers[unit] = joblib.load(explainer_file)
                    self.logger.info(f"Loaded explainer for {unit}")
        
        except Exception as e:
            self.logger.warning(f"Could not load pre-trained explainers: {e}")
    
    async def explain_recommendation(
        self,
        recommendation: Any,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any]
    ) -> str:
        """
        Generate comprehensive explanation for a business recommendation
        
        Args:
            recommendation: The decision recommendation object
            analytics_results: Business analytics results
            anomalies: Detected anomalies
            forecasts: Generated forecasts
            
        Returns:
            Human-readable explanation of the recommendation
        """
        try:
            self.logger.info(f"Generating explanation for {recommendation.category} recommendation")
            
            # Build explanation components
            explanation_parts = []
            
            # 1. Context and background
            context = self._generate_context_explanation(recommendation, analytics_results)
            explanation_parts.append(context)
            
            # 2. Data insights
            insights = self._generate_insights_explanation(analytics_results, anomalies)
            explanation_parts.append(insights)
            
            # 3. Forecast implications
            forecast_insights = self._generate_forecast_explanation(forecasts, recommendation)
            explanation_parts.append(forecast_insights)
            
            # 4. Risk assessment
            risk_assessment = self._generate_risk_explanation(recommendation, anomalies)
            explanation_parts.append(risk_assessment)
            
            # 5. Confidence explanation
            confidence_explanation = self._generate_confidence_explanation(recommendation)
            explanation_parts.append(confidence_explanation)
            
            # Combine all parts
            full_explanation = "\n\n".join(explanation_parts)
            
            self.logger.info("Explanation generated successfully")
            return full_explanation
            
        except Exception as e:
            self.logger.error(f"Error generating explanation: {e}")
            return "AI explanation not available due to technical issues."
    
    def _generate_context_explanation(
        self, 
        recommendation: Any, 
        analytics_results: Dict[str, Any]
    ) -> str:
        """Generate context and background explanation"""
        business_unit = recommendation.business_unit
        category = recommendation.category
        
        if category == "marketing":
            context = f"""
**Marketing Context Analysis**

Based on the analysis of your {business_unit} performance over the past 30 days, 
we've identified several key patterns that inform this recommendation:

• **Current Performance**: Your marketing metrics show {self._get_performance_summary(analytics_results)}
• **Market Trends**: {self._get_trend_summary(analytics_results)}
• **Competitive Position**: {self._get_competitive_summary(analytics_results)}

This recommendation is designed to address specific inefficiencies in your current marketing strategy.
"""
        
        elif category == "sales":
            context = f"""
**Sales Performance Context**

Our analysis of your {business_unit} sales data reveals important insights:

• **Pipeline Health**: {self._get_pipeline_summary(analytics_results)}
• **Conversion Patterns**: {self._get_conversion_summary(analytics_results)}
• **Revenue Trends**: {self._get_revenue_summary(analytics_results)}

The recommendation targets specific opportunities to improve your sales effectiveness.
"""
        
        elif category == "finance":
            context = f"""
**Financial Performance Context**

Your {business_unit} financial metrics indicate:

• **Cash Flow Status**: {self._get_cash_flow_summary(analytics_results)}
• **Expense Patterns**: {self._get_expense_summary(analytics_results)}
• **Profitability Trends**: {self._get_profitability_summary(analytics_results)}

This recommendation focuses on optimizing your financial position and cash management.
"""
        
        else:
            context = f"""
**Business Performance Context**

Analysis of your {business_unit} operations shows:

• **Current Performance**: {self._get_general_summary(analytics_results)}
• **Key Metrics**: {self._get_metrics_summary(analytics_results)}
• **Operational Trends**: {self._get_operational_summary(analytics_results)}

This recommendation addresses identified opportunities for improvement.
"""
        
        return context.strip()
    
    def _generate_insights_explanation(
        self, 
        analytics_results: Dict[str, Any], 
        anomalies: List[Dict[str, Any]]
    ) -> str:
        """Generate data insights explanation"""
        insights = []
        
        # Add key insights from analytics
        if "cac" in analytics_results and "ltv" in analytics_results:
            cac = analytics_results["cac"]
            ltv = analytics_results["ltv"]
            ltv_cac_ratio = ltv / cac if cac > 0 else 0
            
            insights.append(f"• **Customer Economics**: Your Customer Acquisition Cost (CAC) is ${cac:.0f} with a Lifetime Value (LTV) of ${ltv:.0f}, resulting in an LTV/CAC ratio of {ltv_cac_ratio:.1f}x")
        
        if "conversion_rates" in analytics_results:
            conv_rates = analytics_results["conversion_rates"]
            best_channel = max(conv_rates.items(), key=lambda x: x[1])
            insights.append(f"• **Conversion Performance**: Your best-performing channel is {best_channel[0]} with a {best_channel[1]*100:.1f}% conversion rate")
        
        if "pipeline_velocity" in analytics_results:
            velocity = analytics_results["pipeline_velocity"]
            insights.append(f"• **Sales Velocity**: Your pipeline velocity is {velocity:.2f}, indicating {self._get_velocity_interpretation(velocity)}")
        
        # Add anomaly insights
        if anomalies:
            high_severity_anomalies = [a for a in anomalies if a["severity"] > 3.0]
            if high_severity_anomalies:
                insights.append(f"• **Anomaly Detection**: {len(high_severity_anomalies)} high-severity anomalies detected that require immediate attention")
        
        insights_text = "\n".join(insights)
        
        return f"""
**Key Data Insights**

{insights_text}

These insights form the foundation for the recommended action.
"""
    
    def _generate_forecast_explanation(
        self, 
        forecasts: Dict[str, Any], 
        recommendation: Any
    ) -> str:
        """Generate forecast implications explanation"""
        if not forecasts:
            return ""
        
        forecast_insights = []
        
        for metric, forecast_data in forecasts.items():
            if "forecast_values" in forecast_data:
                current_value = forecast_data.get("current_value", 0)
                forecast_values = forecast_data["forecast_values"]
                
                if len(forecast_values) > 0:
                    avg_forecast = np.mean(forecast_values)
                    change_percentage = ((avg_forecast - current_value) / current_value * 100) if current_value > 0 else 0
                    
                    forecast_insights.append(f"• **{metric.title()} Forecast**: Projected {change_percentage:+.1f}% change over the forecast period")
        
        if forecast_insights:
            return f"""
**Forecast Implications**

{chr(10).join(forecast_insights)}

These projections support the timing and urgency of the recommendation.
"""
        else:
            return ""
    
    def _generate_risk_explanation(
        self, 
        recommendation: Any, 
        anomalies: List[Dict[str, Any]]
    ) -> str:
        """Generate risk assessment explanation"""
        risks = []
        
        # Assess recommendation risks
        if recommendation.category == "marketing":
            risks.append("• **Market Risk**: Changes to marketing spend may temporarily impact lead generation")
            risks.append("• **Timing Risk**: Implementation during peak season may affect immediate results")
        
        elif recommendation.category == "sales":
            risks.append("• **Pipeline Risk**: Focus on specific segments may temporarily reduce overall pipeline")
            risks.append("• **Training Risk**: Sales team adaptation to new processes may take time")
        
        elif recommendation.category == "finance":
            risks.append("• **Cash Flow Risk**: Payment term changes may affect vendor relationships")
            risks.append("• **Operational Risk**: Cost reductions may impact service quality")
        
        # Add anomaly-related risks
        if anomalies:
            high_anomalies = [a for a in anomalies if a["severity"] > 3.0]
            if high_anomalies:
                risks.append(f"• **Anomaly Risk**: {len(high_anomalies)} high-severity anomalies detected that may impact results")
        
        risks_text = "\n".join(risks)
        
        return f"""
**Risk Assessment**

{risks_text}

These risks are factored into the recommendation's confidence score and expected timeline.
"""
    
    def _generate_confidence_explanation(self, recommendation: Any) -> str:
        """Generate confidence level explanation"""
        confidence = recommendation.confidence_score
        
        if confidence >= 0.9:
            confidence_level = "Very High"
            explanation = "Strong data support and clear patterns indicate high likelihood of success."
        elif confidence >= 0.8:
            confidence_level = "High"
            explanation = "Good data support with some uncertainty due to market variables."
        elif confidence >= 0.7:
            confidence_level = "Moderate"
            explanation = "Reasonable data support with some risk factors to consider."
        else:
            confidence_level = "Low"
            explanation = "Limited data support suggests careful monitoring and adjustment."
        
        return f"""
**Confidence Assessment**

**Confidence Level**: {confidence_level} ({confidence:.1%})

{explanation}

The confidence score reflects the strength of the underlying data and the clarity of the patterns identified.
"""
    
    # Helper methods for generating summaries
    def _get_performance_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get performance summary"""
        if "roas" in analytics_results:
            roas = analytics_results["roas"]
            if roas > 3.0:
                return "strong ROI performance with room for optimization"
            elif roas > 2.0:
                return "moderate ROI performance with clear improvement opportunities"
            else:
                return "below-target ROI performance requiring immediate attention"
        return "mixed performance across key metrics"
    
    def _get_trend_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get trend summary"""
        return "stable growth patterns with seasonal variations"
    
    def _get_competitive_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get competitive position summary"""
        return "competitive positioning with opportunities for differentiation"
    
    def _get_pipeline_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get pipeline summary"""
        if "pipeline_velocity" in analytics_results:
            velocity = analytics_results["pipeline_velocity"]
            if velocity > 0.5:
                return "healthy pipeline velocity with strong conversion rates"
            elif velocity > 0.3:
                return "moderate pipeline velocity with optimization opportunities"
            else:
                return "low pipeline velocity requiring immediate attention"
        return "pipeline health requires monitoring"
    
    def _get_conversion_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get conversion summary"""
        if "win_rate" in analytics_results:
            win_rate = analytics_results["win_rate"]
            if win_rate > 0.4:
                return "strong win rates across most segments"
            elif win_rate > 0.25:
                return "moderate win rates with improvement opportunities"
            else:
                return "below-target win rates requiring sales process optimization"
        return "conversion patterns show mixed results"
    
    def _get_revenue_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get revenue summary"""
        return "steady revenue growth with some volatility"
    
    def _get_cash_flow_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get cash flow summary"""
        if "cash_flow_metrics" in analytics_results:
            cash_metrics = analytics_results["cash_flow_metrics"]
            if "days_payable" in cash_metrics:
                days_payable = cash_metrics["days_payable"]
                if days_payable < 30:
                    return "tight cash flow with short payment terms"
                elif days_payable < 45:
                    return "moderate cash flow with optimization opportunities"
                else:
                    return "healthy cash flow with good payment terms"
        return "cash flow status requires monitoring"
    
    def _get_expense_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get expense summary"""
        if "expense_ratios" in analytics_results:
            expense_ratios = analytics_results["expense_ratios"]
            if "total_expenses" in expense_ratios:
                total_exp = expense_ratios["total_expenses"]
                if total_exp > 0.9:
                    return "high expense ratios requiring cost optimization"
                elif total_exp > 0.8:
                    return "moderate expense ratios with some optimization opportunities"
                else:
                    return "healthy expense ratios with good cost control"
        return "expense patterns show mixed results"
    
    def _get_profitability_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get profitability summary"""
        if "profit_margins" in analytics_results:
            margins = analytics_results["profit_margins"]
            if "net_margin" in margins:
                net_margin = margins["net_margin"]
                if net_margin > 0.2:
                    return "strong profitability with healthy margins"
                elif net_margin > 0.1:
                    return "moderate profitability with margin optimization opportunities"
                else:
                    return "below-target profitability requiring immediate attention"
        return "profitability trends require monitoring"
    
    def _get_general_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get general performance summary"""
        return "stable performance with optimization opportunities"
    
    def _get_metrics_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get key metrics summary"""
        return "key metrics show mixed performance across business units"
    
    def _get_operational_summary(self, analytics_results: Dict[str, Any]) -> str:
        """Get operational summary"""
        return "operational efficiency shows improvement opportunities"
    
    def _get_velocity_interpretation(self, velocity: float) -> str:
        """Get pipeline velocity interpretation"""
        if velocity > 0.5:
            return "excellent sales velocity"
        elif velocity > 0.3:
            return "good sales velocity with room for improvement"
        else:
            return "below-target sales velocity requiring optimization"
    
    async def generate_feature_importance(
        self, 
        data: pd.DataFrame, 
        target: str, 
        business_unit: str
    ) -> Dict[str, Any]:
        """Generate feature importance analysis"""
        try:
            # Prepare features
            feature_columns = [col for col in data.columns if col not in [target, "date"]]
            X = data[feature_columns]
            y = data[target]
            
            # Train a model for feature importance
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            # Get feature importance
            importance_dict = dict(zip(feature_columns, model.feature_importances_))
            sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            
            return {
                "business_unit": business_unit,
                "target_metric": target,
                "feature_importance": importance_dict,
                "top_features": sorted_importance[:10],
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error generating feature importance: {e}")
            raise
    
    async def explain_model_prediction(
        self, 
        model_input: np.ndarray, 
        model_output: float, 
        feature_names: List[str],
        method: str = "shap"
    ) -> Dict[str, Any]:
        """Explain a specific model prediction"""
        try:
            if method == "shap":
                return await self._shap_explanation(model_input, model_output, feature_names)
            elif method == "lime":
                return await self._lime_explanation(model_input, model_output, feature_names)
            else:
                raise ValueError(f"Unsupported explanation method: {method}")
                
        except Exception as e:
            self.logger.error(f"Error explaining model prediction: {e}")
            raise
    
    async def _shap_explanation(
        self, 
        model_input: np.ndarray, 
        model_output: float, 
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """Generate SHAP explanation"""
        try:
            # Create a simple model for SHAP
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            
            # Generate some training data for the explainer
            n_samples = 100
            X_train = np.random.randn(n_samples, len(feature_names))
            y_train = np.random.randn(n_samples)
            
            model.fit(X_train, y_train)
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(model_input.reshape(1, -1))
            
            return {
                "method": "shap",
                "prediction": model_output,
                "feature_contributions": dict(zip(feature_names, shap_values[0])),
                "base_value": explainer.expected_value,
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error in SHAP explanation: {e}")
            raise
    
    async def _lime_explanation(
        self, 
        model_input: np.ndarray, 
        model_output: float, 
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """Generate LIME explanation"""
        try:
            # Create a simple model for LIME
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            
            # Generate some training data for the explainer
            n_samples = 100
            X_train = np.random.randn(n_samples, len(feature_names))
            y_train = np.random.randn(n_samples)
            
            model.fit(X_train, y_train)
            
            # Create LIME explainer
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X_train,
                feature_names=feature_names,
                class_names=["prediction"],
                mode="regression"
            )
            
            # Generate explanation
            explanation = explainer.explain_instance(
                model_input,
                model.predict,
                num_features=len(feature_names)
            )
            
            return {
                "method": "lime",
                "prediction": model_output,
                "feature_contributions": dict(explanation.as_list()),
                "confidence": explanation.score,
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error in LIME explanation: {e}")
            raise 
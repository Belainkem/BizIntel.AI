"""
BizIntel.AI - Decision Engine
Main AI engine for generating actionable business decisions
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from dataclasses import dataclass

from .forecasting import ForecastingEngine
from .anomaly_detector import AnomalyDetector
from .explainability import ExplainabilityEngine
from connectors.data_manager import DataManager

logger = logging.getLogger(__name__)


@dataclass
class DecisionRecommendation:
    """Structured decision recommendation"""
    recommendation: str
    confidence_score: float
    expected_impact: Dict[str, Any]
    explanation: str
    supporting_data: Dict[str, Any]
    next_steps: List[str]
    business_unit: str
    timeframe: str
    priority: str  # "high", "medium", "low"
    category: str  # "marketing", "sales", "finance", "operations", "hr"


class DecisionEngine:
    """
    Main decision intelligence engine that combines forecasting, 
    anomaly detection, and explainability to generate actionable recommendations
    """
    
    def __init__(
        self,
        forecasting_engine: ForecastingEngine,
        anomaly_detector: AnomalyDetector,
        explainability_engine: ExplainabilityEngine,
        data_manager: DataManager
    ):
        self.forecasting_engine = forecasting_engine
        self.anomaly_detector = anomaly_detector
        self.explainability_engine = explainability_engine
        self.data_manager = data_manager
        self.logger = logging.getLogger(__name__)
        
        # Decision templates for different business scenarios
        self.decision_templates = {
            "marketing": {
                "high_cac_low_ltv": "Reduce ad spend by {percentage}% in {region}; high CAC ({cac}) & low LTV ({ltv})",
                "low_conversion": "Optimize landing page conversion by {percentage}% through A/B testing",
                "seasonal_opportunity": "Increase marketing budget by {percentage}% for {campaign} during peak season"
            },
            "sales": {
                "pipeline_gap": "Focus on {segment} leads; 30% higher conversion rate than current mix",
                "churn_risk": "Implement retention program for {segment} customers; {risk_score}% churn risk",
                "upsell_opportunity": "Target {segment} for upsell; {potential_revenue} additional revenue"
            },
            "finance": {
                "cash_flow_optimization": "Delay {vendor} payments by {days} days; improve cash flow by {amount}",
                "cost_reduction": "Reduce {expense_category} by {percentage}%; {savings} annual savings",
                "investment_opportunity": "Invest {amount} in {opportunity}; {roi}% expected ROI"
            },
            "operations": {
                "efficiency_gap": "Optimize {process} workflow; reduce processing time by {percentage}%",
                "resource_allocation": "Reallocate {resource} from {from_unit} to {to_unit}; {impact} improvement",
                "quality_issue": "Implement quality control for {product}; reduce defects by {percentage}%"
            }
        }
    
    async def initialize(self):
        """Initialize the decision engine"""
        self.logger.info("Initializing Decision Engine...")
        # Load decision models and rules
        await self._load_decision_models()
        self.logger.info("Decision Engine initialized successfully")
    
    async def _load_decision_models(self):
        """Load decision models and business rules"""
        # This would load trained models and business rules
        # For now, we'll use rule-based decision making
        pass
    
    async def generate_decision(
        self,
        business_unit: str,
        timeframe: str = "30d",
        confidence_threshold: float = 0.8,
        include_explanation: bool = True
    ) -> Dict[str, Any]:
        """
        Generate actionable business decision recommendations
        
        Args:
            business_unit: Target business unit (e.g., "marketing", "sales", "finance")
            timeframe: Analysis timeframe (e.g., "30d", "90d")
            confidence_threshold: Minimum confidence score for recommendations
            include_explanation: Whether to include AI explanation
            
        Returns:
            Dictionary containing decision recommendation and metadata
        """
        try:
            self.logger.info(f"Generating decision for {business_unit} over {timeframe}")
            
            # 1. Gather relevant data
            data = await self._gather_business_data(business_unit, timeframe)
            
            # 2. Run analytics
            analytics_results = await self._run_analytics(data, business_unit)
            
            # 3. Detect anomalies
            anomalies = await self._detect_anomalies(data, business_unit)
            
            # 4. Generate forecasts
            forecasts = await self._generate_forecasts(data, business_unit)
            
            # 5. Generate recommendations
            recommendations = await self._generate_recommendations(
                analytics_results, anomalies, forecasts, business_unit
            )
            
            # 6. Filter by confidence threshold
            filtered_recommendations = [
                rec for rec in recommendations 
                if rec.confidence_score >= confidence_threshold
            ]
            
            if not filtered_recommendations:
                return self._create_no_recommendation_response(business_unit)
            
            # 7. Select best recommendation
            best_recommendation = max(
                filtered_recommendations, 
                key=lambda x: x.confidence_score
            )
            
            # 8. Generate explanation if requested
            explanation = ""
            if include_explanation:
                explanation = await self._generate_explanation(
                    best_recommendation, analytics_results, anomalies, forecasts
                )
            
            # 9. Format response
            response = {
                "recommendation": best_recommendation.recommendation,
                "confidence_score": best_recommendation.confidence_score,
                "expected_impact": best_recommendation.expected_impact,
                "explanation": explanation,
                "supporting_data": best_recommendation.supporting_data,
                "next_steps": best_recommendation.next_steps,
                "business_unit": business_unit,
                "timeframe": timeframe,
                "priority": best_recommendation.priority,
                "category": best_recommendation.category,
                "generated_at": datetime.now().isoformat()
            }
            
            self.logger.info(f"Generated decision with {best_recommendation.confidence_score:.2f} confidence")
            return response
            
        except Exception as e:
            self.logger.error(f"Error generating decision: {e}")
            raise
    
    async def _gather_business_data(
        self, 
        business_unit: str, 
        timeframe: str
    ) -> Dict[str, Any]:
        """Gather relevant business data for analysis"""
        try:
            # Get data from various sources based on business unit
            data = {}
            
            if business_unit == "marketing":
                data.update({
                    "campaign_performance": await self.data_manager.get_marketing_data(timeframe),
                    "conversion_rates": await self.data_manager.get_conversion_data(timeframe),
                    "cost_metrics": await self.data_manager.get_cost_data(timeframe),
                    "customer_segments": await self.data_manager.get_customer_data(timeframe)
                })
            elif business_unit == "sales":
                data.update({
                    "sales_pipeline": await self.data_manager.get_sales_data(timeframe),
                    "revenue_metrics": await self.data_manager.get_revenue_data(timeframe),
                    "customer_data": await self.data_manager.get_customer_data(timeframe),
                    "churn_data": await self.data_manager.get_churn_data(timeframe)
                })
            elif business_unit == "finance":
                data.update({
                    "financial_metrics": await self.data_manager.get_financial_data(timeframe),
                    "cash_flow": await self.data_manager.get_cash_flow_data(timeframe),
                    "expense_data": await self.data_manager.get_expense_data(timeframe),
                    "budget_data": await self.data_manager.get_budget_data(timeframe)
                })
            else:
                # General business data
                data.update({
                    "general_metrics": await self.data_manager.get_general_data(timeframe),
                    "kpi_data": await self.data_manager.get_kpi_data(timeframe)
                })
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error gathering business data: {e}")
            raise
    
    async def _run_analytics(
        self, 
        data: Dict[str, Any], 
        business_unit: str
    ) -> Dict[str, Any]:
        """Run business analytics on the gathered data"""
        analytics_results = {}
        
        try:
            # Calculate key metrics based on business unit
            if business_unit == "marketing":
                analytics_results.update({
                    "cac": self._calculate_cac(data),
                    "ltv": self._calculate_ltv(data),
                    "roas": self._calculate_roas(data),
                    "conversion_rates": self._calculate_conversion_rates(data),
                    "channel_performance": self._analyze_channel_performance(data)
                })
            elif business_unit == "sales":
                analytics_results.update({
                    "pipeline_velocity": self._calculate_pipeline_velocity(data),
                    "win_rate": self._calculate_win_rate(data),
                    "average_deal_size": self._calculate_average_deal_size(data),
                    "sales_efficiency": self._calculate_sales_efficiency(data)
                })
            elif business_unit == "finance":
                analytics_results.update({
                    "profit_margins": self._calculate_profit_margins(data),
                    "cash_flow_metrics": self._calculate_cash_flow_metrics(data),
                    "expense_ratios": self._calculate_expense_ratios(data),
                    "roi_metrics": self._calculate_roi_metrics(data)
                })
            
            return analytics_results
            
        except Exception as e:
            self.logger.error(f"Error running analytics: {e}")
            raise
    
    async def _detect_anomalies(
        self, 
        data: Dict[str, Any], 
        business_unit: str
    ) -> List[Dict[str, Any]]:
        """Detect anomalies in business metrics"""
        try:
            anomalies = []
            
            # Detect anomalies for key metrics
            key_metrics = self._get_key_metrics(business_unit)
            
            for metric in key_metrics:
                if metric in data:
                    metric_anomalies = await self.anomaly_detector.detect_anomalies(
                        metric=metric,
                        business_unit=business_unit,
                        data=data[metric]
                    )
                    anomalies.extend(metric_anomalies)
            
            return anomalies
            
        except Exception as e:
            self.logger.error(f"Error detecting anomalies: {e}")
            raise
    
    async def _generate_forecasts(
        self, 
        data: Dict[str, Any], 
        business_unit: str
    ) -> Dict[str, Any]:
        """Generate forecasts for key business metrics"""
        try:
            forecasts = {}
            
            # Generate forecasts for key metrics
            key_metrics = self._get_key_metrics(business_unit)
            
            for metric in key_metrics:
                if metric in data:
                    forecast = await self.forecasting_engine.forecast(
                        metric=metric,
                        business_unit=business_unit,
                        data=data[metric]
                    )
                    forecasts[metric] = forecast
            
            return forecasts
            
        except Exception as e:
            self.logger.error(f"Error generating forecasts: {e}")
            raise
    
    async def _generate_recommendations(
        self,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any],
        business_unit: str
    ) -> List[DecisionRecommendation]:
        """Generate actionable recommendations based on analysis"""
        recommendations = []
        
        try:
            # Generate recommendations based on business unit
            if business_unit == "marketing":
                recommendations.extend(
                    await self._generate_marketing_recommendations(
                        analytics_results, anomalies, forecasts
                    )
                )
            elif business_unit == "sales":
                recommendations.extend(
                    await self._generate_sales_recommendations(
                        analytics_results, anomalies, forecasts
                    )
                )
            elif business_unit == "finance":
                recommendations.extend(
                    await self._generate_finance_recommendations(
                        analytics_results, anomalies, forecasts
                    )
                )
            else:
                recommendations.extend(
                    await self._generate_general_recommendations(
                        analytics_results, anomalies, forecasts, business_unit
                    )
                )
            
            return recommendations
            
        except Exception as e:
            self.logger.error(f"Error generating recommendations: {e}")
            raise
    
    async def _generate_marketing_recommendations(
        self,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any]
    ) -> List[DecisionRecommendation]:
        """Generate marketing-specific recommendations"""
        recommendations = []
        
        # Example: High CAC, Low LTV scenario
        if analytics_results.get("cac", 0) > 100 and analytics_results.get("ltv", 0) < 200:
            recommendation = DecisionRecommendation(
                recommendation=f"Reduce ad spend by 12% in North Zone; high CAC ({analytics_results['cac']:.0f}) & low LTV ({analytics_results['ltv']:.0f})",
                confidence_score=0.85,
                expected_impact={
                    "cost_reduction": "12%",
                    "improved_roi": "15%",
                    "timeline": "30 days"
                },
                explanation="High customer acquisition cost combined with low lifetime value indicates inefficient marketing spend",
                supporting_data={
                    "cac": analytics_results.get("cac", 0),
                    "ltv": analytics_results.get("ltv", 0),
                    "roas": analytics_results.get("roas", 0)
                },
                next_steps=[
                    "Audit current marketing campaigns",
                    "Identify high-performing channels",
                    "Optimize targeting parameters",
                    "Implement A/B testing for ad copy"
                ],
                business_unit="marketing",
                timeframe="30d",
                priority="high",
                category="marketing"
            )
            recommendations.append(recommendation)
        
        return recommendations
    
    async def _generate_sales_recommendations(
        self,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any]
    ) -> List[DecisionRecommendation]:
        """Generate sales-specific recommendations"""
        recommendations = []
        
        # Example: Pipeline velocity optimization
        if analytics_results.get("pipeline_velocity", 0) < 0.3:
            recommendation = DecisionRecommendation(
                recommendation="Focus on high-value leads in Enterprise segment; 40% higher conversion rate",
                confidence_score=0.82,
                expected_impact={
                    "conversion_improvement": "40%",
                    "revenue_increase": "25%",
                    "timeline": "60 days"
                },
                explanation="Low pipeline velocity indicates opportunities to optimize lead qualification and sales process",
                supporting_data={
                    "pipeline_velocity": analytics_results.get("pipeline_velocity", 0),
                    "win_rate": analytics_results.get("win_rate", 0),
                    "average_deal_size": analytics_results.get("average_deal_size", 0)
                },
                next_steps=[
                    "Review lead scoring criteria",
                    "Implement sales enablement tools",
                    "Train sales team on qualification",
                    "Optimize follow-up sequences"
                ],
                business_unit="sales",
                timeframe="30d",
                priority="medium",
                category="sales"
            )
            recommendations.append(recommendation)
        
        return recommendations
    
    async def _generate_finance_recommendations(
        self,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any]
    ) -> List[DecisionRecommendation]:
        """Generate finance-specific recommendations"""
        recommendations = []
        
        # Example: Cash flow optimization
        if analytics_results.get("cash_flow_metrics", {}).get("days_payable", 0) < 30:
            recommendation = DecisionRecommendation(
                recommendation="Extend payment terms with key vendors by 15 days; improve cash flow by $50K monthly",
                confidence_score=0.78,
                expected_impact={
                    "cash_flow_improvement": "$50K/month",
                    "payment_extension": "15 days",
                    "timeline": "Immediate"
                },
                explanation="Short payment terms are constraining cash flow and limiting investment opportunities",
                supporting_data={
                    "days_payable": analytics_results.get("cash_flow_metrics", {}).get("days_payable", 0),
                    "cash_balance": analytics_results.get("cash_flow_metrics", {}).get("cash_balance", 0),
                    "expense_ratio": analytics_results.get("expense_ratios", {}).get("total_expenses", 0)
                },
                next_steps=[
                    "Negotiate payment terms with vendors",
                    "Implement vendor payment schedule",
                    "Monitor cash flow metrics",
                    "Review expense optimization opportunities"
                ],
                business_unit="finance",
                timeframe="30d",
                priority="medium",
                category="finance"
            )
            recommendations.append(recommendation)
        
        return recommendations
    
    async def _generate_general_recommendations(
        self,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any],
        business_unit: str
    ) -> List[DecisionRecommendation]:
        """Generate general business recommendations"""
        recommendations = []
        
        # Default recommendation if no specific patterns are detected
        recommendation = DecisionRecommendation(
            recommendation="Monitor key performance indicators and implement data-driven optimization strategies",
            confidence_score=0.65,
            expected_impact={
                "improvement": "10-15%",
                "timeline": "90 days"
            },
            explanation="General recommendation based on current business metrics and trends",
            supporting_data=analytics_results,
            next_steps=[
                "Establish KPI monitoring dashboard",
                "Implement regular performance reviews",
                "Develop optimization strategies",
                "Track improvement metrics"
            ],
            business_unit=business_unit,
            timeframe="30d",
            priority="low",
            category="general"
        )
        recommendations.append(recommendation)
        
        return recommendations
    
    async def _generate_explanation(
        self,
        recommendation: DecisionRecommendation,
        analytics_results: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        forecasts: Dict[str, Any]
    ) -> str:
        """Generate AI explanation for the recommendation"""
        try:
            explanation = await self.explainability_engine.explain_recommendation(
                recommendation=recommendation,
                analytics_results=analytics_results,
                anomalies=anomalies,
                forecasts=forecasts
            )
            return explanation
        except Exception as e:
            self.logger.error(f"Error generating explanation: {e}")
            return "AI explanation not available"
    
    def _create_no_recommendation_response(self, business_unit: str) -> Dict[str, Any]:
        """Create response when no recommendations meet confidence threshold"""
        return {
            "recommendation": "Continue monitoring current performance metrics",
            "confidence_score": 0.0,
            "expected_impact": {"status": "maintain"},
            "explanation": "No high-confidence recommendations available at this time",
            "supporting_data": {},
            "next_steps": ["Continue monitoring", "Review data quality", "Adjust thresholds if needed"],
            "business_unit": business_unit,
            "priority": "low",
            "category": "general"
        }
    
    # Helper methods for analytics calculations
    def _calculate_cac(self, data: Dict[str, Any]) -> float:
        """Calculate Customer Acquisition Cost"""
        # Implementation would use actual marketing spend and new customer data
        return 150.0  # Placeholder
    
    def _calculate_ltv(self, data: Dict[str, Any]) -> float:
        """Calculate Customer Lifetime Value"""
        # Implementation would use customer revenue and retention data
        return 300.0  # Placeholder
    
    def _calculate_roas(self, data: Dict[str, Any]) -> float:
        """Calculate Return on Ad Spend"""
        # Implementation would use revenue and ad spend data
        return 2.5  # Placeholder
    
    def _calculate_conversion_rates(self, data: Dict[str, Any]) -> Dict[str, float]:
        """Calculate conversion rates by channel"""
        return {"website": 0.025, "social": 0.018, "email": 0.032}
    
    def _analyze_channel_performance(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze marketing channel performance"""
        return {"best_channel": "email", "worst_channel": "social", "opportunity": "website_optimization"}
    
    def _calculate_pipeline_velocity(self, data: Dict[str, Any]) -> float:
        """Calculate sales pipeline velocity"""
        return 0.25  # Placeholder
    
    def _calculate_win_rate(self, data: Dict[str, Any]) -> float:
        """Calculate sales win rate"""
        return 0.35  # Placeholder
    
    def _calculate_average_deal_size(self, data: Dict[str, Any]) -> float:
        """Calculate average deal size"""
        return 15000.0  # Placeholder
    
    def _calculate_sales_efficiency(self, data: Dict[str, Any]) -> float:
        """Calculate sales efficiency metrics"""
        return 0.65  # Placeholder
    
    def _calculate_profit_margins(self, data: Dict[str, Any]) -> Dict[str, float]:
        """Calculate profit margins"""
        return {"gross_margin": 0.65, "net_margin": 0.15}
    
    def _calculate_cash_flow_metrics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate cash flow metrics"""
        return {"days_payable": 25, "cash_balance": 50000, "burn_rate": 15000}
    
    def _calculate_expense_ratios(self, data: Dict[str, Any]) -> Dict[str, float]:
        """Calculate expense ratios"""
        return {"total_expenses": 0.85, "marketing_expense": 0.25, "operational_expense": 0.45}
    
    def _calculate_roi_metrics(self, data: Dict[str, Any]) -> Dict[str, float]:
        """Calculate ROI metrics"""
        return {"marketing_roi": 2.5, "sales_roi": 3.2, "operational_roi": 1.8}
    
    def _get_key_metrics(self, business_unit: str) -> List[str]:
        """Get key metrics for a business unit"""
        metrics_map = {
            "marketing": ["cac", "ltv", "roas", "conversion_rates"],
            "sales": ["pipeline_velocity", "win_rate", "average_deal_size"],
            "finance": ["profit_margins", "cash_flow_metrics", "expense_ratios"],
            "operations": ["efficiency_metrics", "quality_metrics", "resource_utilization"]
        }
        return metrics_map.get(business_unit, ["general_metrics"]) 
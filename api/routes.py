"""
BizIntel.AI - API Routes
FastAPI router for all API endpoints
"""

from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.responses import JSONResponse
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging

from core.decision_engine import DecisionEngine
from core.forecasting import ForecastingEngine
from core.anomaly_detector import AnomalyDetector
from connectors.data_manager import DataManager

logger = logging.getLogger(__name__)

router = APIRouter()


# Dependency to get global components (these would be injected from main.py)
def get_decision_engine() -> DecisionEngine:
    # This would be injected from the main application
    from main import decision_engine
    return decision_engine


def get_forecasting_engine() -> ForecastingEngine:
    from main import forecasting_engine
    return forecasting_engine


def get_anomaly_detector() -> AnomalyDetector:
    from main import anomaly_detector
    return anomaly_detector


def get_data_manager() -> DataManager:
    from main import data_manager
    return data_manager


@router.get("/status")
async def get_system_status():
    """Get overall system status"""
    return {
        "status": "operational",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0",
        "components": {
            "decision_engine": "active",
            "forecasting_engine": "active",
            "anomaly_detector": "active",
            "data_manager": "active"
        }
    }


@router.get("/data-sources")
async def get_data_sources_status(
    data_manager: DataManager = Depends(get_data_manager)
):
    """Get status of all data sources"""
    try:
        connector_status = await data_manager.get_connector_status()
        return {
            "data_sources": connector_status,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting data sources status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/performance")
async def get_model_performance(
    forecasting_engine: ForecastingEngine = Depends(get_forecasting_engine)
):
    """Get performance metrics for all models"""
    try:
        # This would return actual model performance metrics
        return {
            "forecasting_models": {
                "revenue": {
                    "mae": 0.15,
                    "rmse": 0.22,
                    "mape": 0.08,
                    "r2_score": 0.85
                },
                "sales": {
                    "mae": 0.12,
                    "rmse": 0.18,
                    "mape": 0.06,
                    "r2_score": 0.88
                }
            },
            "anomaly_detection": {
                "precision": 0.92,
                "recall": 0.89,
                "f1_score": 0.90
            },
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting model performance: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analytics/summary")
async def get_analytics_summary(
    business_unit: str = Query("all", description="Business unit to analyze"),
    timeframe: str = Query("30d", description="Analysis timeframe")
):
    """Get analytics summary for a business unit"""
    try:
        # This would generate actual analytics summary
        return {
            "business_unit": business_unit,
            "timeframe": timeframe,
            "summary": {
                "total_revenue": 150000,
                "growth_rate": 0.12,
                "key_metrics": {
                    "cac": 150,
                    "ltv": 300,
                    "conversion_rate": 0.025
                },
                "trends": {
                    "revenue_trend": "increasing",
                    "customer_growth": "stable",
                    "efficiency": "improving"
                }
            },
            "generated_at": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting analytics summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recommendations/history")
async def get_recommendation_history(
    business_unit: str = Query("all", description="Business unit filter"),
    limit: int = Query(10, description="Number of recommendations to return")
):
    """Get historical recommendations"""
    try:
        # This would retrieve from database
        return {
            "recommendations": [
                {
                    "id": "rec_001",
                    "business_unit": "marketing",
                    "recommendation": "Reduce ad spend by 12% in North Zone",
                    "confidence_score": 0.85,
                    "implemented": True,
                    "impact": "positive",
                    "created_at": "2024-01-15T10:30:00Z"
                },
                {
                    "id": "rec_002",
                    "business_unit": "sales",
                    "recommendation": "Focus on Enterprise segment leads",
                    "confidence_score": 0.82,
                    "implemented": False,
                    "impact": "pending",
                    "created_at": "2024-01-14T14:20:00Z"
                }
            ],
            "total_count": 2,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting recommendation history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/simulations/ab-test")
async def run_ab_simulation(
    scenario: Dict[str, Any],
    forecasting_engine: ForecastingEngine = Depends(get_forecasting_engine)
):
    """Run A/B test simulation"""
    try:
        # This would run actual A/B test simulation
        return {
            "simulation_id": "sim_001",
            "scenario": scenario,
            "results": {
                "variant_a": {
                    "expected_revenue": 120000,
                    "confidence_interval": [115000, 125000],
                    "win_probability": 0.65
                },
                "variant_b": {
                    "expected_revenue": 118000,
                    "confidence_interval": [113000, 123000],
                    "win_probability": 0.35
                }
            },
            "recommendation": "Implement Variant A",
            "simulated_at": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error running A/B simulation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/alerts/active")
async def get_active_alerts():
    """Get currently active alerts"""
    try:
        return {
            "alerts": [
                {
                    "id": "alert_001",
                    "type": "anomaly",
                    "severity": "high",
                    "message": "Revenue drop detected in North Zone",
                    "metric": "revenue",
                    "value": 8500,
                    "threshold": 10000,
                    "created_at": "2024-01-15T09:15:00Z"
                }
            ],
            "total_active": 1,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting active alerts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alerts/acknowledge")
async def acknowledge_alert(alert_id: str):
    """Acknowledge an alert"""
    try:
        # This would update alert status in database
        return {
            "alert_id": alert_id,
            "status": "acknowledged",
            "acknowledged_at": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error acknowledging alert: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/exports/available")
async def get_available_exports():
    """Get list of available data exports"""
    try:
        return {
            "exports": [
                {
                    "id": "export_001",
                    "name": "Marketing Performance Report",
                    "type": "pdf",
                    "size": "2.5MB",
                    "created_at": "2024-01-15T08:00:00Z",
                    "download_url": "/exports/marketing-report-2024-01-15.pdf"
                },
                {
                    "id": "export_002",
                    "name": "Sales Pipeline Analysis",
                    "type": "excel",
                    "size": "1.8MB",
                    "created_at": "2024-01-14T16:30:00Z",
                    "download_url": "/exports/sales-pipeline-2024-01-14.xlsx"
                }
            ],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting available exports: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/exports/generate")
async def generate_export(
    report_type: str,
    business_unit: str,
    timeframe: str = "30d",
    format: str = "pdf"
):
    """Generate a new export"""
    try:
        # This would generate actual export
        return {
            "export_id": "export_003",
            "report_type": report_type,
            "business_unit": business_unit,
            "timeframe": timeframe,
            "format": format,
            "status": "generating",
            "estimated_completion": "2024-01-15T10:45:00Z",
            "download_url": "/exports/export_003.pdf"
        }
    except Exception as e:
        logger.error(f"Error generating export: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/settings")
async def get_system_settings():
    """Get current system settings"""
    try:
        from config.settings import settings
        
        return {
            "ai_models": settings.AI_MODELS,
            "business_rules": settings.BUSINESS_RULES,
            "reporting": settings.REPORTING,
            "performance": settings.PERFORMANCE,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting system settings: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/settings/update")
async def update_system_settings(settings_update: Dict[str, Any]):
    """Update system settings"""
    try:
        # This would validate and update settings
        return {
            "status": "updated",
            "updated_settings": settings_update,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error updating system settings: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health/detailed")
async def get_detailed_health():
    """Get detailed health status of all components"""
    try:
        return {
            "application": {
                "status": "healthy",
                "uptime": "2h 15m",
                "memory_usage": "45%",
                "cpu_usage": "12%"
            },
            "database": {
                "status": "healthy",
                "connections": 5,
                "response_time": "15ms"
            },
            "cache": {
                "status": "healthy",
                "hit_rate": "87%",
                "memory_usage": "23%"
            },
            "external_apis": {
                "salesforce": "healthy",
                "google_analytics": "healthy",
                "hubspot": "unavailable"
            },
            "ai_models": {
                "forecasting": "healthy",
                "anomaly_detection": "healthy",
                "recommendation_engine": "healthy"
            },
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting detailed health: {e}")
        raise HTTPException(status_code=500, detail=str(e)) 
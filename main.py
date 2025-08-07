#!/usr/bin/env python3
"""
BizIntel.AI - Autonomous Decision Intelligence Agent
Main application entry point
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

import uvicorn
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from core.decision_engine import DecisionEngine
from core.forecasting import ForecastingEngine
from core.anomaly_detector import AnomalyDetector
from core.explainability import ExplainabilityEngine
from connectors.data_manager import DataManager
from reporting.executive_summary import ExecutiveSummaryGenerator
from reporting.powerpoint_gen import PowerPointGenerator
from api.routes import router as api_router
from config.settings import Settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global settings
settings = Settings()

# Global components
decision_engine: DecisionEngine = None
forecasting_engine: ForecastingEngine = None
anomaly_detector: AnomalyDetector = None
explainability_engine: ExplainabilityEngine = None
data_manager: DataManager = None
executive_summary_gen: ExecutiveSummaryGenerator = None
powerpoint_gen: PowerPointGenerator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global decision_engine, forecasting_engine, anomaly_detector
    global explainability_engine, data_manager, executive_summary_gen, powerpoint_gen
    
    # Startup
    logger.info("🚀 Starting BizIntel.AI - Autonomous Decision Intelligence Agent")
    
    try:
        # Initialize core components
        data_manager = DataManager()
        await data_manager.initialize()
        
        forecasting_engine = ForecastingEngine()
        await forecasting_engine.initialize()
        
        anomaly_detector = AnomalyDetector()
        await anomaly_detector.initialize()
        
        explainability_engine = ExplainabilityEngine()
        await explainability_engine.initialize()
        
        decision_engine = DecisionEngine(
            forecasting_engine=forecasting_engine,
            anomaly_detector=anomaly_detector,
            explainability_engine=explainability_engine,
            data_manager=data_manager
        )
        await decision_engine.initialize()
        
        executive_summary_gen = ExecutiveSummaryGenerator()
        powerpoint_gen = PowerPointGenerator()
        
        logger.info("✅ All core components initialized successfully")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize components: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down BizIntel.AI")
    try:
        if data_manager:
            await data_manager.cleanup()
        logger.info("✅ Cleanup completed")
    except Exception as e:
        logger.error(f"❌ Error during cleanup: {e}")


# Create FastAPI app
app = FastAPI(
    title="BizIntel.AI - Autonomous Decision Intelligence Agent",
    description="Your Chief Data Scientist in a Box - Transforming data into actionable business decisions",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")


# Pydantic models for API
class DecisionRequest(BaseModel):
    business_unit: str
    timeframe: str = "30d"
    confidence_threshold: float = 0.8
    include_explanation: bool = True


class DecisionResponse(BaseModel):
    recommendation: str
    confidence_score: float
    expected_impact: Dict[str, Any]
    explanation: str
    supporting_data: Dict[str, Any]
    next_steps: list[str]


class ForecastingRequest(BaseModel):
    metric: str
    business_unit: str
    forecast_period: str = "90d"
    include_confidence_intervals: bool = True


class AnomalyRequest(BaseModel):
    metric: str
    business_unit: str
    sensitivity: float = 0.1
    lookback_period: str = "30d"


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "BizIntel.AI",
        "version": "1.0.0",
        "components": {
            "decision_engine": decision_engine is not None,
            "forecasting_engine": forecasting_engine is not None,
            "anomaly_detector": anomaly_detector is not None,
            "data_manager": data_manager is not None
        }
    }


# Main decision endpoint
@app.post("/api/v1/decisions", response_model=DecisionResponse)
async def get_decision(request: DecisionRequest):
    """Get AI-powered business decision recommendations"""
    try:
        if not decision_engine:
            raise HTTPException(status_code=503, detail="Decision engine not initialized")
        
        decision = await decision_engine.generate_decision(
            business_unit=request.business_unit,
            timeframe=request.timeframe,
            confidence_threshold=request.confidence_threshold,
            include_explanation=request.include_explanation
        )
        
        return DecisionResponse(**decision)
        
    except Exception as e:
        logger.error(f"Error generating decision: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Forecasting endpoint
@app.post("/api/v1/forecast")
async def get_forecast(request: ForecastingRequest):
    """Get multi-variate forecasting predictions"""
    try:
        if not forecasting_engine:
            raise HTTPException(status_code=503, detail="Forecasting engine not initialized")
        
        forecast = await forecasting_engine.forecast(
            metric=request.metric,
            business_unit=request.business_unit,
            forecast_period=request.forecast_period,
            include_confidence_intervals=request.include_confidence_intervals
        )
        
        return forecast
        
    except Exception as e:
        logger.error(f"Error generating forecast: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Anomaly detection endpoint
@app.post("/api/v1/anomalies")
async def detect_anomalies(request: AnomalyRequest):
    """Detect anomalies in business metrics"""
    try:
        if not anomaly_detector:
            raise HTTPException(status_code=503, detail="Anomaly detector not initialized")
        
        anomalies = await anomaly_detector.detect_anomalies(
            metric=request.metric,
            business_unit=request.business_unit,
            sensitivity=request.sensitivity,
            lookback_period=request.lookback_period
        )
        
        return anomalies
        
    except Exception as e:
        logger.error(f"Error detecting anomalies: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Executive summary endpoint
@app.get("/api/v1/executive-summary")
async def get_executive_summary(
    business_unit: str = "all",
    timeframe: str = "30d",
    format: str = "json"
):
    """Generate executive summary"""
    try:
        if not executive_summary_gen:
            raise HTTPException(status_code=503, detail="Executive summary generator not initialized")
        
        summary = await executive_summary_gen.generate_summary(
            business_unit=business_unit,
            timeframe=timeframe,
            format=format
        )
        
        return summary
        
    except Exception as e:
        logger.error(f"Error generating executive summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# PowerPoint generation endpoint
@app.post("/api/v1/powerpoint")
async def generate_powerpoint(
    business_unit: str = "all",
    timeframe: str = "30d",
    include_charts: bool = True
):
    """Generate PowerPoint presentation"""
    try:
        if not powerpoint_gen:
            raise HTTPException(status_code=503, detail="PowerPoint generator not initialized")
        
        presentation = await powerpoint_gen.generate_presentation(
            business_unit=business_unit,
            timeframe=timeframe,
            include_charts=include_charts
        )
        
        return {"message": "PowerPoint generated successfully", "file_path": presentation}
        
    except Exception as e:
        logger.error(f"Error generating PowerPoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with service information"""
    return {
        "service": "BizIntel.AI - Autonomous Decision Intelligence Agent",
        "description": "Your Chief Data Scientist in a Box",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "decisions": "/api/v1/decisions",
            "forecast": "/api/v1/forecast",
            "anomalies": "/api/v1/anomalies",
            "executive_summary": "/api/v1/executive-summary",
            "powerpoint": "/api/v1/powerpoint",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    ) 
"""
BizIntel.AI - Configuration Settings
Central configuration management for the application
"""

import os
from typing import Dict, Any, Optional
from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path


class Settings(BaseSettings):
    """Application settings and configuration"""
    
    # Application
    APP_NAME: str = "BizIntel.AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = Field(default=False, env="DEBUG")
    
    # Server
    HOST: str = Field(default="0.0.0.0", env="HOST")
    PORT: int = Field(default=8000, env="PORT")
    
    # Database
    DATABASE_URL: str = Field(
        default="postgresql://user:password@localhost/bizintel",
        env="DATABASE_URL"
    )
    REDIS_URL: str = Field(
        default="redis://localhost:6379/0",
        env="REDIS_URL"
    )
    
    # AI/ML Models
    MODEL_PATH: str = Field(default="models", env="MODEL_PATH")
    FORECASTING_MODEL_PATH: str = Field(default="models/forecasting", env="FORECASTING_MODEL_PATH")
    ANOMALY_MODEL_PATH: str = Field(default="models/anomaly", env="ANOMALY_MODEL_PATH")
    EXPLAINABILITY_MODEL_PATH: str = Field(default="models/explainability", env="EXPLAINABILITY_MODEL_PATH")
    
    # Security
    JWT_SECRET: str = Field(default="your-secret-key", env="JWT_SECRET")
    
    # External APIs
    OPENAI_API_KEY: str = Field(default="", env="OPENAI_API_KEY")
    GOOGLE_ANALYTICS_API_KEY: str = Field(default="", env="GOOGLE_ANALYTICS_API_KEY")
    GOOGLE_ANALYTICS_VIEW_ID: str = Field(default="", env="GOOGLE_ANALYTICS_VIEW_ID")
    
    # Salesforce Configuration
    SALESFORCE_CLIENT_ID: str = Field(default="", env="SALESFORCE_CLIENT_ID")
    SALESFORCE_CLIENT_SECRET: str = Field(default="", env="SALESFORCE_CLIENT_SECRET")
    SALESFORCE_USERNAME: str = Field(default="", env="SALESFORCE_USERNAME")
    SALESFORCE_PASSWORD: str = Field(default="", env="SALESFORCE_PASSWORD")
    
    # Data Sources
    DATA_SOURCES: Dict[str, Any] = {
        "erp": {
            "sap": {
                "enabled": True,
                "connection_string": "sap://user:pass@host:port",
                "timeout": 30
            },
            "oracle": {
                "enabled": False,
                "connection_string": "oracle://user:pass@host:port",
                "timeout": 30
            },
            "dynamics": {
                "enabled": False,
                "connection_string": "dynamics://user:pass@host:port",
                "timeout": 30
            }
        },
        "crm": {
            "salesforce": {
                "enabled": True,
                "connection_string": "sf://user:pass@host:port",
                "timeout": 30
            },
            "hubspot": {
                "enabled": False,
                "connection_string": "hubspot://api_key@host",
                "timeout": 30
            },
            "pipedrive": {
                "enabled": False,
                "connection_string": "pipedrive://api_key@host",
                "timeout": 30
            }
        },
        "marketing": {
            "google_analytics": {
                "enabled": True,
                "connection_string": "ga://api_key@host",
                "timeout": 30
            },
            "facebook_ads": {
                "enabled": False,
                "connection_string": "fb://api_key@host",
                "timeout": 30
            },
            "linkedin_ads": {
                "enabled": False,
                "connection_string": "linkedin://api_key@host",
                "timeout": 30
            }
        },
        "finance": {
            "quickbooks": {
                "enabled": False,
                "connection_string": "qb://api_key@host",
                "timeout": 30
            },
            "xero": {
                "enabled": False,
                "connection_string": "xero://api_key@host",
                "timeout": 30
            }
        }
    }
    
    # AI Model Configuration
    AI_MODELS: Dict[str, Any] = {
        "forecasting": {
            "algorithm": "prophet",
            "confidence_level": 0.95,
            "max_forecast_period": 365,
            "seasonality": {
                "yearly": True,
                "monthly": True,
                "weekly": True,
                "daily": False
            }
        },
        "anomaly_detection": {
            "algorithm": "isolation_forest",
            "sensitivity": 0.1,
            "contamination": 0.1,
            "n_estimators": 100
        },
        "recommendation_engine": {
            "algorithm": "collaborative_filtering",
            "min_confidence": 0.8,
            "max_recommendations": 5,
            "similarity_threshold": 0.7
        },
        "explainability": {
            "method": "shap",
            "max_features": 10,
            "confidence_threshold": 0.8
        }
    }
    
    # Business Rules
    BUSINESS_RULES: Dict[str, Any] = {
        "marketing": {
            "cac_threshold": 150.0,
            "ltv_threshold": 300.0,
            "roas_threshold": 2.5,
            "conversion_rate_threshold": 0.025
        },
        "sales": {
            "pipeline_velocity_threshold": 0.3,
            "win_rate_threshold": 0.25,
            "deal_size_threshold": 10000.0,
            "churn_rate_threshold": 0.05
        },
        "finance": {
            "cash_flow_threshold": 50000.0,
            "expense_ratio_threshold": 0.85,
            "profit_margin_threshold": 0.15,
            "days_payable_threshold": 30
        },
        "operations": {
            "efficiency_threshold": 0.8,
            "quality_threshold": 0.95,
            "resource_utilization_threshold": 0.85
        }
    }
    
    # Reporting
    REPORTING: Dict[str, Any] = {
        "executive_summary": {
            "max_insights": 5,
            "include_charts": True,
            "format": "json"
        },
        "powerpoint": {
            "template_path": "templates/powerpoint",
            "include_charts": True,
            "max_slides": 10
        },
        "dashboard": {
            "refresh_interval": 300,  # 5 minutes
            "max_data_points": 1000,
            "chart_types": ["line", "bar", "pie", "scatter"]
        }
    }
    
    # Security
    SECURITY: Dict[str, Any] = {
        "jwt_secret": Field(default="your-secret-key", env="JWT_SECRET"),
        "jwt_algorithm": "HS256",
        "jwt_expiration": 3600,  # 1 hour
        "cors_origins": ["*"],
        "rate_limit": {
            "requests_per_minute": 60,
            "burst_size": 10
        }
    }
    
    # Monitoring
    MONITORING: Dict[str, Any] = {
        "prometheus": {
            "enabled": True,
            "port": 9090
        },
        "logging": {
            "level": "INFO",
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "file": "logs/bizintel.log"
        },
        "alerts": {
            "email": {
                "enabled": False,
                "smtp_server": "smtp.gmail.com",
                "smtp_port": 587,
                "username": "",
                "password": ""
            },
            "slack": {
                "enabled": False,
                "webhook_url": ""
            }
        }
    }
    
    # Performance
    PERFORMANCE: Dict[str, Any] = {
        "max_workers": 4,
        "timeout": 30,
        "cache_ttl": 3600,  # 1 hour
        "batch_size": 1000,
        "max_memory_usage": "2GB"
    }
    
    # External APIs
    EXTERNAL_APIS: Dict[str, Any] = {
        "openai": {
            "enabled": False,
            "api_key": Field(default="", env="OPENAI_API_KEY"),
            "model": "gpt-4",
            "max_tokens": 1000
        },
        "google_analytics": {
            "enabled": True,
            "api_key": Field(default="", env="GOOGLE_ANALYTICS_API_KEY"),
            "view_id": Field(default="", env="GOOGLE_ANALYTICS_VIEW_ID")
        },
        "salesforce": {
            "enabled": True,
            "client_id": Field(default="", env="SALESFORCE_CLIENT_ID"),
            "client_secret": Field(default="", env="SALESFORCE_CLIENT_SECRET"),
            "username": Field(default="", env="SALESFORCE_USERNAME"),
            "password": Field(default="", env="SALESFORCE_PASSWORD")
        }
    }
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"  # Ignore extra fields from .env file
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Ensure required directories exist"""
        directories = [
            self.MODEL_PATH,
            self.FORECASTING_MODEL_PATH,
            self.ANOMALY_MODEL_PATH,
            self.EXPLAINABILITY_MODEL_PATH,
            "logs",
            "data",
            "reports",
            "templates"
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def get_data_source_config(self, source_type: str, source_name: str) -> Optional[Dict[str, Any]]:
        """Get configuration for a specific data source"""
        return self.DATA_SOURCES.get(source_type, {}).get(source_name)
    
    def get_business_rule(self, business_unit: str, rule_name: str) -> Optional[Any]:
        """Get business rule for a specific unit and rule"""
        return self.BUSINESS_RULES.get(business_unit, {}).get(rule_name)
    
    def get_ai_model_config(self, model_type: str) -> Optional[Dict[str, Any]]:
        """Get AI model configuration"""
        return self.AI_MODELS.get(model_type)
    
    def is_data_source_enabled(self, source_type: str, source_name: str) -> bool:
        """Check if a data source is enabled"""
        config = self.get_data_source_config(source_type, source_name)
        return config.get("enabled", False) if config else False
    
    def get_external_api_config(self, api_name: str) -> Optional[Dict[str, Any]]:
        """Get external API configuration"""
        return self.EXTERNAL_APIS.get(api_name)
    
    def is_external_api_enabled(self, api_name: str) -> bool:
        """Check if an external API is enabled"""
        config = self.get_external_api_config(api_name)
        return config.get("enabled", False) if config else False


# Global settings instance
settings = Settings() 
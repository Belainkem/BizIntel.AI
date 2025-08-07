"""
BizIntel.AI - Data Manager
Central data management and connector for business data sources
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
import aiohttp
import json
import os

from config.settings import settings

logger = logging.getLogger(__name__)


class DataConnector(ABC):
    """Abstract base class for data connectors"""
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection to data source"""
        pass
    
    @abstractmethod
    async def disconnect(self):
        """Disconnect from data source"""
        pass
    
    @abstractmethod
    async def get_data(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Retrieve data from source"""
        pass
    
    @abstractmethod
    async def test_connection(self) -> bool:
        """Test connection to data source"""
        pass


class MockDataConnector(DataConnector):
    """Mock data connector for testing and development"""
    
    def __init__(self, source_name: str):
        self.source_name = source_name
        self.connected = False
        self.logger = logging.getLogger(__name__)
    
    async def connect(self) -> bool:
        """Mock connection"""
        self.connected = True
        self.logger.info(f"Mock connection established to {self.source_name}")
        return True
    
    async def disconnect(self):
        """Mock disconnection"""
        self.connected = False
        self.logger.info(f"Mock connection closed to {self.source_name}")
    
    async def get_data(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Generate mock data based on query"""
        if not self.connected:
            raise ConnectionError(f"Not connected to {self.source_name}")
        
        # Generate sample data based on query parameters
        start_date = query.get("start_date", datetime.now() - timedelta(days=30))
        end_date = query.get("end_date", datetime.now())
        metrics = query.get("metrics", ["value"])
        
        # Generate date range
        date_range = pd.date_range(start=start_date, end=end_date, freq="D")
        
        # Generate mock data
        data = {}
        data["date"] = date_range
        
        for metric in metrics:
            if metric == "revenue":
                base_value = 10000
                trend = np.linspace(0, 5000, len(date_range))
                seasonality = 2000 * np.sin(2 * np.pi * np.arange(len(date_range)) / 7)
                noise = np.random.normal(0, 500, len(date_range))
                data[metric] = base_value + trend + seasonality + noise
            elif metric == "sales":
                base_value = 100
                trend = np.linspace(0, 50, len(date_range))
                weekly_pattern = 20 * np.sin(2 * np.pi * np.arange(len(date_range)) / 7)
                noise = np.random.normal(0, 10, len(date_range))
                data[metric] = base_value + trend + weekly_pattern + noise
            elif metric == "cac":
                base_value = 150
                trend = np.linspace(0, -20, len(date_range))
                volatility = np.random.normal(0, 15, len(date_range))
                data[metric] = base_value + trend + volatility
            elif metric == "conversion_rate":
                base_value = 0.025
                trend = np.linspace(0, 0.005, len(date_range))
                noise = np.random.normal(0, 0.002, len(date_range))
                data[metric] = base_value + trend + noise
            else:
                # Generic metric
                base_value = 1000
                trend = np.linspace(0, 200, len(date_range))
                noise = np.random.normal(0, 50, len(date_range))
                data[metric] = base_value + trend + noise
        
        return pd.DataFrame(data)
    
    async def test_connection(self) -> bool:
        """Test mock connection"""
        return self.connected


class SalesforceConnector(DataConnector):
    """Salesforce CRM data connector"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.session = None
        self.access_token = None
        self.instance_url = None
        self.connected = False
        self.logger = logging.getLogger(__name__)
    
    async def connect(self) -> bool:
        """Connect to Salesforce API"""
        try:
            # In a real implementation, this would authenticate with Salesforce
            # For now, we'll simulate a successful connection
            self.connected = True
            self.logger.info("Connected to Salesforce")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to Salesforce: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from Salesforce"""
        if self.session:
            await self.session.close()
        self.connected = False
        self.logger.info("Disconnected from Salesforce")
    
    async def get_data(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Retrieve data from Salesforce"""
        if not self.connected:
            raise ConnectionError("Not connected to Salesforce")
        
        # Mock Salesforce data
        return await self._generate_salesforce_data(query)
    
    async def _generate_salesforce_data(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Generate mock Salesforce data"""
        start_date = query.get("start_date", datetime.now() - timedelta(days=30))
        end_date = query.get("end_date", datetime.now())
        
        date_range = pd.date_range(start=start_date, end=end_date, freq="D")
        
        # Generate sales pipeline data
        data = {
            "date": date_range,
            "leads": np.random.poisson(50, len(date_range)),
            "opportunities": np.random.poisson(20, len(date_range)),
            "deals_closed": np.random.poisson(8, len(date_range)),
            "revenue": np.random.normal(15000, 5000, len(date_range)),
            "pipeline_value": np.random.normal(100000, 20000, len(date_range))
        }
        
        return pd.DataFrame(data)
    
    async def test_connection(self) -> bool:
        """Test Salesforce connection"""
        return self.connected


class GoogleAnalyticsConnector(DataConnector):
    """Google Analytics data connector"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.connected = False
        self.logger = logging.getLogger(__name__)
    
    async def connect(self) -> bool:
        """Connect to Google Analytics API"""
        try:
            # In a real implementation, this would authenticate with Google Analytics
            self.connected = True
            self.logger.info("Connected to Google Analytics")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to Google Analytics: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from Google Analytics"""
        self.connected = False
        self.logger.info("Disconnected from Google Analytics")
    
    async def get_data(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Retrieve data from Google Analytics"""
        if not self.connected:
            raise ConnectionError("Not connected to Google Analytics")
        
        # Mock Google Analytics data
        return await self._generate_ga_data(query)
    
    async def _generate_ga_data(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Generate mock Google Analytics data"""
        start_date = query.get("start_date", datetime.now() - timedelta(days=30))
        end_date = query.get("end_date", datetime.now())
        
        date_range = pd.date_range(start=start_date, end=end_date, freq="D")
        
        # Generate marketing data
        data = {
            "date": date_range,
            "sessions": np.random.poisson(1000, len(date_range)),
            "users": np.random.poisson(800, len(date_range)),
            "pageviews": np.random.poisson(3000, len(date_range)),
            "bounce_rate": np.random.beta(2, 8, len(date_range)),
            "avg_session_duration": np.random.normal(180, 30, len(date_range)),
            "conversion_rate": np.random.beta(2, 98, len(date_range))
        }
        
        return pd.DataFrame(data)
    
    async def test_connection(self) -> bool:
        """Test Google Analytics connection"""
        return self.connected


class DataManager:
    """
    Central data manager for handling all business data sources
    """
    
    def __init__(self):
        self.connectors = {}
        self.connected = False
        self.logger = logging.getLogger(__name__)
    
    async def initialize(self):
        """Initialize data manager and establish connections"""
        self.logger.info("Initializing Data Manager...")
        
        try:
            # Initialize connectors for enabled data sources
            await self._initialize_connectors()
            
            # Test connections
            await self._test_connections()
            
            self.connected = True
            self.logger.info("Data Manager initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Data Manager: {e}")
            raise
    
    async def _initialize_connectors(self):
        """Initialize data connectors"""
        # Initialize CRM connectors
        if settings.is_data_source_enabled("crm", "salesforce"):
            sf_config = settings.get_data_source_config("crm", "salesforce")
            self.connectors["salesforce"] = SalesforceConnector(sf_config)
        
        # Initialize marketing connectors
        if settings.is_data_source_enabled("marketing", "google_analytics"):
            ga_config = settings.get_data_source_config("marketing", "google_analytics")
            self.connectors["google_analytics"] = GoogleAnalyticsConnector(ga_config)
        
        # Initialize mock connectors for development
        self.connectors["mock_erp"] = MockDataConnector("ERP")
        self.connectors["mock_finance"] = MockDataConnector("Finance")
        self.connectors["mock_hr"] = MockDataConnector("HR")
        
        # Connect to all connectors
        for name, connector in self.connectors.items():
            try:
                await connector.connect()
                self.logger.info(f"Connected to {name}")
            except Exception as e:
                self.logger.warning(f"Failed to connect to {name}: {e}")
    
    async def _test_connections(self):
        """Test all data source connections"""
        for name, connector in self.connectors.items():
            try:
                if await connector.test_connection():
                    self.logger.info(f"Connection test passed for {name}")
                else:
                    self.logger.warning(f"Connection test failed for {name}")
            except Exception as e:
                self.logger.error(f"Error testing connection to {name}: {e}")
    
    async def cleanup(self):
        """Cleanup data manager resources"""
        self.logger.info("Cleaning up Data Manager...")
        
        for name, connector in self.connectors.items():
            try:
                await connector.disconnect()
                self.logger.info(f"Disconnected from {name}")
            except Exception as e:
                self.logger.error(f"Error disconnecting from {name}: {e}")
        
        self.connected = False
    
    # Data retrieval methods for different business units
    async def get_marketing_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get marketing data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["sessions", "users", "conversion_rate", "bounce_rate"]
            }
            
            if "google_analytics" in self.connectors:
                return await self.connectors["google_analytics"].get_data(query)
            else:
                return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting marketing data: {e}")
            raise
    
    async def get_sales_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get sales data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["leads", "opportunities", "deals_closed", "revenue"]
            }
            
            if "salesforce" in self.connectors:
                return await self.connectors["salesforce"].get_data(query)
            else:
                return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting sales data: {e}")
            raise
    
    async def get_financial_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get financial data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["revenue", "expenses", "profit", "cash_flow"]
            }
            
            return await self.connectors["mock_finance"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting financial data: {e}")
            raise
    
    async def get_customer_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get customer data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["customers", "churn_rate", "ltv", "satisfaction"]
            }
            
            return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting customer data: {e}")
            raise
    
    async def get_conversion_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get conversion data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["conversion_rate", "cac", "roas"]
            }
            
            return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting conversion data: {e}")
            raise
    
    async def get_cost_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get cost data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["marketing_cost", "operational_cost", "cac"]
            }
            
            return await self.connectors["mock_finance"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting cost data: {e}")
            raise
    
    async def get_revenue_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get revenue data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["revenue", "growth_rate", "recurring_revenue"]
            }
            
            return await self.connectors["mock_finance"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting revenue data: {e}")
            raise
    
    async def get_churn_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get churn data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["churn_rate", "retention_rate", "customer_lifetime"]
            }
            
            return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting churn data: {e}")
            raise
    
    async def get_cash_flow_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get cash flow data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["cash_flow", "operating_cash_flow", "free_cash_flow"]
            }
            
            return await self.connectors["mock_finance"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting cash flow data: {e}")
            raise
    
    async def get_expense_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get expense data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["total_expenses", "marketing_expenses", "operational_expenses"]
            }
            
            return await self.connectors["mock_finance"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting expense data: {e}")
            raise
    
    async def get_budget_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get budget data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["budget", "actual", "variance"]
            }
            
            return await self.connectors["mock_finance"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting budget data: {e}")
            raise
    
    async def get_general_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get general business data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["value"]
            }
            
            return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting general data: {e}")
            raise
    
    async def get_kpi_data(self, timeframe: str = "30d") -> pd.DataFrame:
        """Get KPI data"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self._parse_timeframe(timeframe))
            
            query = {
                "start_date": start_date,
                "end_date": end_date,
                "metrics": ["kpi_value", "target", "performance"]
            }
            
            return await self.connectors["mock_erp"].get_data(query)
                
        except Exception as e:
            self.logger.error(f"Error getting KPI data: {e}")
            raise
    
    def _parse_timeframe(self, timeframe: str) -> int:
        """Parse timeframe string to number of days"""
        timeframe_map = {
            "7d": 7,
            "14d": 14,
            "30d": 30,
            "60d": 60,
            "90d": 90,
            "180d": 180,
            "1y": 365
        }
        return timeframe_map.get(timeframe, 30)
    
    async def get_connector_status(self) -> Dict[str, bool]:
        """Get status of all connectors"""
        status = {}
        for name, connector in self.connectors.items():
            try:
                status[name] = await connector.test_connection()
            except Exception:
                status[name] = False
        return status 
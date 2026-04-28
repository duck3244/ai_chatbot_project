"""
Time series prediction model using Prophet
"""
import pandas as pd
import numpy as np
from prophet import Prophet
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta
from config import PREDICTION_MODEL
from utils.data_processor import DataProcessor


class PredictionModel:
    """
    Time series forecasting using Facebook Prophet
    """
    
    def __init__(self):
        """Initialize prediction model"""
        self.model = None
        self.data_processor = DataProcessor()
        self.trained_data = None
        
    def train(
        self,
        data: pd.DataFrame,
        date_column: str = 'date',
        value_column: str = 'price'
    ):
        """
        Train Prophet model on historical data
        
        Args:
            data: Historical time series data
            date_column: Name of date column
            value_column: Name of value column
        """
        # Prepare data in Prophet format
        df = self.data_processor.prepare_time_series_data(
            data, date_column, value_column
        )
        
        self.trained_data = df
        
        # Initialize and fit Prophet model with error handling
        try:
            # Try with parameters from config
            prophet_params = PREDICTION_MODEL.get('prophet_params', {})
            self.model = Prophet(
                daily_seasonality=prophet_params.get('daily_seasonality', True),
                weekly_seasonality=prophet_params.get('weekly_seasonality', True),
            )
        except Exception as e:
            print(f"Warning: Prophet init with params failed: {e}")
            # Fallback to default Prophet
            self.model = Prophet()
        
        print("Training prediction model...")
        self.model.fit(df)
        print("Model training completed")
    
    def predict(
        self,
        periods: Optional[int] = None,
        freq: str = 'D'
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Make future predictions
        
        Args:
            periods: Number of periods to forecast
            freq: Frequency of predictions ('D' for daily, 'W' for weekly)
            
        Returns:
            Tuple of (forecast_dataframe, summary_dict)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if periods is None:
            periods = PREDICTION_MODEL['forecast_periods']
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        # Extract last prediction
        last_prediction = forecast.iloc[-1]
        
        # Get current value (last historical value)
        current_value = self.trained_data['y'].iloc[-1]
        
        # Format summary
        summary = self.data_processor.format_prediction_response(
            predictions=forecast.tail(periods),
            original_value=current_value,
        )
        
        return forecast, summary
    
    def predict_specific_date(
        self,
        target_date: str
    ) -> Dict:
        """
        Predict value for a specific date
        
        Args:
            target_date: Target date in 'YYYY-MM-DD' format
            
        Returns:
            Prediction summary dictionary
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        target_dt = pd.to_datetime(target_date)
        last_date = self.trained_data['ds'].iloc[-1]
        
        # Calculate periods needed
        periods = (target_dt - last_date).days
        
        if periods < 0:
            raise ValueError("Target date is before the last training date")
        
        # Make prediction
        forecast, summary = self.predict(periods=periods)
        
        return summary
    
    def get_trend_components(self) -> pd.DataFrame:
        """
        Get trend components (trend, seasonality, etc.)
        
        Returns:
            DataFrame with trend components
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        future = self.model.make_future_dataframe(
            periods=PREDICTION_MODEL['forecast_periods']
        )
        forecast = self.model.predict(future)
        
        return forecast[['ds', 'trend', 'yhat', 'yhat_lower', 'yhat_upper']]


class StockPredictionModel(PredictionModel):
    """
    Specialized prediction model for stock prices
    """

    def __init__(self):
        super().__init__()
        self.stock_name = None
        # Memoize per (stock, horizon). Sample data is regenerated each call
        # with fresh randomness, so without this the same query keeps yielding
        # different numbers and pays Prophet's ~5–10s fit cost every request.
        self._cache: Dict[Tuple[str, int], Dict] = {}

    def load_stock_data(self, stock_name: str, use_sample: bool = True) -> pd.DataFrame:
        """
        Load stock data for prediction
        
        Args:
            stock_name: Name of stock
            use_sample: If True, generate sample data
            
        Returns:
            Stock price dataframe
        """
        self.stock_name = stock_name
        
        if use_sample:
            # Generate sample data
            print(f"Generating sample data for {stock_name}")
            data = self.data_processor.generate_sample_stock_data(
                periods=365,
                initial_price=50000 if '삼성' in stock_name else 100000
            )
        else:
            # In production, load from database or API
            # data = load_from_database(stock_name)
            raise NotImplementedError("Real data loading not implemented")
        
        return data
    
    def predict_stock_price(
        self,
        stock_name: str,
        days_ahead: int = 7
    ) -> Dict:
        """
        Predict stock price for given stock

        Args:
            stock_name: Name of stock
            days_ahead: Number of days to predict ahead

        Returns:
            Prediction summary
        """
        cache_key = (stock_name, days_ahead)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        data = self.load_stock_data(stock_name)
        self.train(data, date_column='date', value_column='price')
        forecast, summary = self.predict(periods=days_ahead)

        summary['stock_name'] = stock_name
        summary['prediction_date'] = (
            datetime.now() + timedelta(days=days_ahead)
        ).strftime('%Y-%m-%d')

        self._cache[cache_key] = summary
        return summary


class RealEstatePredictionModel(PredictionModel):
    """
    Specialized prediction model for real estate prices
    """

    def __init__(self):
        super().__init__()
        self.location = None
        # See StockPredictionModel._cache for rationale.
        self._cache: Dict[Tuple[str, int], Dict] = {}

    def predict_real_estate_price(
        self,
        location: str,
        months_ahead: int = 12
    ) -> Dict:
        """
        Predict real estate prices

        Args:
            location: Location/region name
            months_ahead: Number of months to predict ahead

        Returns:
            Prediction summary
        """
        cache_key = (location, months_ahead)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        self.location = location
        print(f"Generating sample data for {location}")
        data = self.data_processor.generate_sample_stock_data(
            periods=730,  # 2 years of data
            initial_price=500000000,  # 5억 원
            volatility=0.01
        )

        self.train(data, date_column='date', value_column='price')

        # Predict using weekly frequency. 1 month ≈ 4.345 weeks; round to nearest week.
        weeks = max(1, round(months_ahead * 4.345))
        forecast, summary = self.predict(periods=weeks, freq='W')

        summary['location'] = location
        summary['prediction_period'] = f"{months_ahead}개월 후"

        self._cache[cache_key] = summary
        return summary

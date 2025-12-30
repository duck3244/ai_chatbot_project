"""
Data processing utilities for time series and text data
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional


class DataProcessor:
    """Utility class for data preprocessing"""
    
    @staticmethod
    def prepare_time_series_data(
        data: pd.DataFrame,
        date_column: str = 'date',
        value_column: str = 'price'
    ) -> pd.DataFrame:
        """
        Prepare time series data for Prophet model
        
        Args:
            data: Input dataframe
            date_column: Name of date column
            value_column: Name of value column
            
        Returns:
            Dataframe with 'ds' and 'y' columns (Prophet format)
        """
        df = data.copy()
        
        # Ensure date column is datetime
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Rename columns to Prophet format
        df = df.rename(columns={
            date_column: 'ds',
            value_column: 'y'
        })
        
        # Sort by date
        df = df.sort_values('ds').reset_index(drop=True)
        
        return df[['ds', 'y']]
    
    @staticmethod
    def generate_sample_stock_data(
        start_date: str = '2023-01-01',
        periods: int = 365,
        initial_price: float = 100000,
        volatility: float = 0.02
    ) -> pd.DataFrame:
        """
        Generate synthetic stock price data for testing
        
        Args:
            start_date: Starting date
            periods: Number of days
            initial_price: Initial stock price
            volatility: Price volatility
            
        Returns:
            Dataframe with date and price columns
        """
        dates = pd.date_range(start=start_date, periods=periods, freq='D')
        
        # Generate random walk
        returns = np.random.normal(0.001, volatility, periods)
        prices = initial_price * np.exp(np.cumsum(returns))
        
        # Add some trend and seasonality
        trend = np.linspace(0, 0.3, periods)
        seasonality = 0.1 * np.sin(np.linspace(0, 4 * np.pi, periods))
        
        prices = prices * (1 + trend + seasonality)
        
        df = pd.DataFrame({
            'date': dates,
            'price': prices,
            'volume': np.random.randint(1000000, 5000000, periods)
        })
        
        return df
    
    @staticmethod
    def translate_to_english(text: str) -> str:
        """
        Simple translation helper for image prompts
        Maps common Korean words to English
        
        Args:
            text: Korean text
            
        Returns:
            Translated English text
        """
        translation_dict = {
            '고양이': 'cat',
            '강아지': 'dog',
            '바다': 'ocean',
            '산': 'mountain',
            '석양': 'sunset',
            '아침': 'morning',
            '밤': 'night',
            '하늘': 'sky',
            '구름': 'cloud',
            '나무': 'tree',
            '꽃': 'flower',
            '집': 'house',
            '도시': 'city',
            '자연': 'nature',
            '사람': 'person',
            '아름다운': 'beautiful',
            '평화로운': 'peaceful',
            '화려한': 'colorful',
        }
        
        result = text
        for korean, english in translation_dict.items():
            result = result.replace(korean, english)
        
        return result
    
    @staticmethod
    def format_prediction_response(
        predictions: pd.DataFrame,
        original_value: float,
        confidence_interval: Optional[tuple] = None
    ) -> Dict:
        """
        Format prediction results into readable response
        
        Args:
            predictions: Prophet prediction dataframe
            original_value: Current value
            confidence_interval: (lower, upper) bounds
            
        Returns:
            Formatted response dictionary
        """
        last_prediction = predictions.iloc[-1]
        predicted_value = last_prediction['yhat']
        change_percent = ((predicted_value - original_value) / original_value) * 100
        
        response = {
            'predicted_value': round(predicted_value, 2),
            'current_value': round(original_value, 2),
            'change_percent': round(change_percent, 2),
            'direction': '상승' if change_percent > 0 else '하락',
            'confidence_lower': round(last_prediction.get('yhat_lower', predicted_value * 0.95), 2),
            'confidence_upper': round(last_prediction.get('yhat_upper', predicted_value * 1.05), 2),
        }
        
        return response

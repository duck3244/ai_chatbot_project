"""
Generate sample stock data for testing
"""
import pandas as pd
import os
from utils.data_processor import DataProcessor


def generate_sample_data():
    """Generate and save sample stock data"""
    
    # Create data directory
    os.makedirs('./data', exist_ok=True)
    
    processor = DataProcessor()
    
    # Generate sample stock data
    print("Generating sample stock data...")
    stock_data = processor.generate_sample_stock_data(
        start_date='2023-01-01',
        periods=365,
        initial_price=50000,  # 50,000 KRW
        volatility=0.02
    )
    
    # Save to CSV
    output_path = './data/sample_stock_data.csv'
    stock_data.to_csv(output_path, index=False)
    
    print(f"Sample data saved to: {output_path}")
    print(f"Data shape: {stock_data.shape}")
    print(f"\nFirst few rows:")
    print(stock_data.head())
    print(f"\nLast few rows:")
    print(stock_data.tail())
    
    # Generate statistics
    print(f"\nStatistics:")
    print(f"Price range: {stock_data['price'].min():,.0f} - {stock_data['price'].max():,.0f}")
    print(f"Average price: {stock_data['price'].mean():,.0f}")
    print(f"Price std dev: {stock_data['price'].std():,.0f}")


if __name__ == "__main__":
    generate_sample_data()

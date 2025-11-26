import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os
from typing import Tuple, Optional

class GoldDataLoader:
    """
    A class to load and preprocess gold price data.
    """
    
    def __init__(self, ticker: str = 'GC=F', start_date: str = '2010-01-01'):
        """
        Initialize the GoldDataLoader.
        
        Args:
            ticker (str): Ticker symbol for gold (default: 'GC=F' for Gold Futures)
            start_date (str): Start date in 'YYYY-MM-DD' format
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        self.data = None
    
    def load_data(self, interval: str = '1d') -> pd.DataFrame:
        """
        Load gold price data from Yahoo Finance.
        
        Args:
            interval (str): Data interval ('1d', '1h', '1m', etc.)
            
        Returns:
            pd.DataFrame: DataFrame containing OHLCV data
        """
        print(f"Loading {self.ticker} data from {self.start_date} to {self.end_date}...")
        self.data = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            interval=interval,
            progress=False
        )
        
        # Reset index to make Date a column
        self.data = self.data.reset_index()
        
        # Ensure proper datetime format
        if 'Date' in self.data.columns:
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            self.data = self.data.set_index('Date')
        
        print(f"Loaded {len(self.data)} rows of data.")
        return self.data
    
    def save_data(self, filepath: str) -> None:
        """
        Save the loaded data to a CSV file.
        
        Args:
            filepath (str): Path to save the CSV file
        """
        if self.data is not None:
            self.data.to_csv(filepath)
            print(f"Data saved to {filepath}")
        else:
            raise ValueError("No data to save. Call load_data() first.")
    
    def load_saved_data(self, filepath: str) -> pd.DataFrame:
        """
        Load data from a previously saved CSV file.
        
        Args:
            filepath (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
        self.data = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
        print(f"Loaded {len(self.data)} rows from {filepath}")
        return self.data


def split_train_test(data: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into training and testing sets based on time.
    
    Args:
        data (pd.DataFrame): Input DataFrame with datetime index
        test_size (float): Proportion of data to use for testing (0.0 to 1.0)
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_data, test_data)
    """
    split_idx = int(len(data) * (1 - test_size))
    train_data = data.iloc[:split_idx]
    test_data = data.iloc[split_idx:]
    
    print(f"Split data into {len(train_data)} training and {len(test_data)} testing samples.")
    return train_data, test_data

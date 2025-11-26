"""Data loading module for the trading bot."""
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
import logging
import requests
from datetime import datetime, timedelta
from pathlib import Path

from ..config import get_config

logger = logging.getLogger(__name__)

class DataLoader:
    """Handles loading of market data from various sources."""
    
    def __init__(self):
        self.config = get_config()
        self.data_source = self.config.get('data.source', 'csv')
        self.data_cache = {}
        
    def load_data(self, symbol: str = None, force_reload: bool = False) -> pd.DataFrame:
        """Load market data for the given symbol.
        
        Args:
            symbol: The trading symbol to load data for
            force_reload: If True, force reload data even if it's in cache
            
        Returns:
            DataFrame containing the market data with datetime index
        """
        if symbol is None:
            symbol = self.config.get('data.symbols', ['XAUUSD'])[0]
            
        # Return cached data if available and not forcing reload
        if not force_reload and symbol in self.data_cache:
            return self.data_cache[symbol].copy()
        
        logger.info(f"Loading data for {symbol} from {self.data_source}")
        
        if self.data_source.lower() == 'csv':
            df = self._load_from_csv(symbol)
        elif self.data_source.lower() == 'api':
            df = self._load_from_api(symbol)
        else:
            raise ValueError(f"Unsupported data source: {self.data_source}")
        
        # Cache the loaded data
        self.data_cache[symbol] = df
        
        return df.copy()
    
    def _load_from_csv(self, symbol: str) -> pd.DataFrame:
        """Load data from a CSV file.
        
        Args:
            symbol: The trading symbol to load data for
            
        Returns:
            DataFrame with datetime index
        """
        csv_path = self.config.get('data.csv_path', 'data/raw/gold_prices.csv')
        
        # Resolve relative paths relative to the project root
        if not os.path.isabs(csv_path):
            project_root = Path(__file__).parent.parent.parent
            csv_path = project_root / csv_path
        
        try:
            # Try different encodings and separators
            try:
                df = pd.read_csv(csv_path, parse_dates=['date'], index_col='date')
            except (UnicodeDecodeError, ValueError):
                df = pd.read_csv(csv_path, encoding='latin1', parse_dates=['date'], index_col='date')
            
            # Ensure required columns exist
            required_columns = ['open', 'high', 'low', 'close']
            for col in required_columns:
                if col not in df.columns:
                    raise ValueError(f"CSV is missing required column: {col}")
            
            # Sort by date
            df = df.sort_index()
            
            # Ensure we have a valid datetime index
            if not isinstance(df.index, pd.DatetimeIndex):
                raise ValueError("Could not parse dates. Ensure 'date' column exists and is in a standard format.")
            
            # Ensure no duplicate indices
            if df.index.duplicated().any():
                df = df[~df.index.duplicated(keep='first')]
                logger.warning("Duplicate timestamps found and removed.")
            
            logger.info(f"Successfully loaded data from {csv_path}")
            return df
            
        except FileNotFoundError:
            raise FileNotFoundError(f"CSV file not found at {csv_path}")
    
    def _load_from_api(self, symbol: str) -> pd.DataFrame:
        """Load data from an API.
        
        Args:
            symbol: The trading symbol to load data for
            
        Returns:
            DataFrame with datetime index
        """
        base_url = self.config.get('data.api.base_url', '')
        endpoint = self.config.get('data.api.endpoint', '')
        api_key = self.config.get('data.api.api_key', '')
        timeframe = self.config.get('data.timeframe', '1h')
        start_date = self.config.get('data.start_date', '2020-01-01')
        end_date = self.config.get('data.end_date', datetime.now().strftime('%Y-%m-%d'))
        
        if not all([base_url, endpoint, api_key]):
            raise ValueError("API configuration is incomplete. Check your config.yaml")
        
        # Convert dates to datetime objects
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        # Calculate number of days between start and end
        days = (end_dt - start_dt).days + 1
        
        # Initialize empty dataframe to store results
        all_data = []
        
        # API might have rate limits, so we'll fetch data in chunks
        chunk_size = 30  # days
        
        for i in range(0, days, chunk_size):
            chunk_start = start_dt + timedelta(days=i)
            chunk_end = min(chunk_start + timedelta(days=chunk_size - 1), end_dt)
            
            params = {
                'symbol': symbol,
                'timeframe': timeframe,
                'from': chunk_start.strftime('%Y-%m-%d'),
                'to': chunk_end.strftime('%Y-%m-%d'),
                'apikey': api_key
            }
            
            try:
                response = requests.get(f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}", 
                                      params=params)
                response.raise_for_status()
                
                # Parse response (adjust based on actual API response format)
                data = response.json()
                
                # Convert to DataFrame (adjust based on actual API response format)
                df = pd.DataFrame(data['data'])
                df['date'] = pd.to_datetime(df['timestamp'], unit='ms')  # Adjust timestamp parsing as needed
                df.set_index('date', inplace=True)
                
                all_data.append(df)
                
                logger.info(f"Fetched data from {chunk_start.date()} to {chunk_end.date()}")
                
            except requests.exceptions.RequestException as e:
                logger.error(f"Error fetching data from API: {e}")
                raise
        
        if not all_data:
            raise ValueError("No data received from the API")
        
        # Combine all chunks
        df = pd.concat(all_data)
        
        # Sort by date and remove duplicates
        df = df.sort_index()
        df = df[~df.index.duplicated(keep='first')]
        
        logger.info(f"Successfully loaded {len(df)} rows of data from API")
        return df
    
    def get_available_symbols(self) -> List[str]:
        """Get list of available symbols from the data source."""
        if self.data_source.lower() == 'csv':
            # For CSV, we can only check the file name or content
            csv_path = self.config.get('data.csv_path', 'data/raw/gold_prices.csv')
            if not os.path.isabs(csv_path):
                project_root = Path(__file__).parent.parent.parent
                csv_path = project_root / csv_path
            
            # Extract symbol from filename as a simple approach
            symbol = os.path.splitext(os.path.basename(csv_path))[0]
            return [symbol]
            
        elif self.data_source.lower() == 'api':
            # For API, we can return the configured symbols or make an API call
            return self.config.get('data.symbols', ['XAUUSD'])
        
        return []
    
    def get_timeframe(self) -> str:
        """Get the current timeframe setting."""
        return self.config.get('data.timeframe', '1h')
    
    def set_timeframe(self, timeframe: str):
        """Set the timeframe for data loading."""
        self.config.update('data.timeframe', timeframe)
        logger.info(f"Timeframe set to {timeframe}")
    
    def set_data_source(self, source: str):
        """Set the data source (csv or api)."""
        if source.lower() not in ['csv', 'api']:
            raise ValueError("Data source must be either 'csv' or 'api'")
        self.data_source = source.lower()
        self.config.update('data.source', self.data_source)
        logger.info(f"Data source set to {self.data_source}")


def resample_data(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample OHLCV data to a different timeframe.
    
    Args:
        df: DataFrame with OHLCV data and datetime index
        timeframe: Target timeframe (e.g., '1h', '4h', '1d')
        
    Returns:
        Resampled DataFrame
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex")
    
    # Define aggregation rules for OHLCV data
    ohlc_dict = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last'
    }
    
    # Add volume if it exists
    if 'volume' in df.columns:
        ohlc_dict['volume'] = 'sum'
    
    # Resample
    resampled = df.resample(timeframe).agg(ohlc_dict).dropna()
    
    return resampled

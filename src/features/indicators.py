"""Feature engineering module for the trading bot."""
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
import logging
import talib
from enum import Enum

from ..config import get_config

logger = logging.getLogger(__name__)

class MarketStructure(Enum):
    """Market structure types for Smart Money Concepts."""
    UPTREND = 1
    DOWNTREND = -1
    RANGE = 0
    UNKNOWN = None

class FeatureEngineer:
    """Handles feature engineering for the trading bot."""
    
    def __init__(self):
        self.config = get_config()
        self.sma_windows = self.config.get('features.sma_windows', [20, 50, 100, 200])
        self.rsi_window = self.config.get('features.rsi_window', 14)
        self.atr_window = self.config.get('features.atr_window', 14)
        self.ob_lookback = self.config.get('features.ob_lookback', 20)
        self.fvg_lookback = self.config.get('features.fvg_lookback', 5)
        
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators to the DataFrame.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added technical indicators
        """
        if df.empty:
            return df
            
        df = df.copy()
        
        # Simple Moving Averages
        for window in self.sma_windows:
            df[f'sma_{window}'] = talib.SMA(df['close'], timeperiod=window)
        
        # RSI
        df['rsi'] = talib.RSI(df['close'], timeperiod=self.rsi_window)
        
        # ATR (Average True Range)
        df['atr'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=self.atr_window)
        
        # MACD
        macd, macd_signal, macd_hist = talib.MACD(df['close'])
        df['macd'] = macd
        df['macd_signal'] = macd_signal
        df['macd_hist'] = macd_hist
        
        # Bollinger Bands
        upper, middle, lower = talib.BBANDS(df['close'], timeperiod=20, nbdevup=2, nbdevdn=2)
        df['bb_upper'] = upper
        df['bb_middle'] = middle
        df['bb_lower'] = lower
        
        # Volume indicators if volume data is available
        if 'volume' in df.columns:
            df['volume_sma'] = talib.SMA(df['volume'], timeperiod=20)
            df['obv'] = talib.OBV(df['close'], df['volume'])
        
        return df
    
    def add_smc_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Smart Money Concepts features to the DataFrame.
        
        Args:
            df: DataFrame with OHLCV data and technical indicators
            
        Returns:
            DataFrame with added SMC features
        """
        if df.empty:
            return df
            
        df = df.copy()
        
        # 1. Market Structure Shifts (MSS)
        df = self._add_market_structure(df)
        
        # 2. Order Blocks (OB)
        df = self._add_order_blocks(df)
        
        # 3. Fair Value Gaps (FVG)
        df = self._add_fair_value_gaps(df)
        
        # 4. Liquidity Sweeps
        df = self._add_liquidity_sweeps(df)
        
        return df
    
    def _add_market_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify market structure shifts."""
        df = df.copy()
        
        # Initialize columns
        df['market_structure'] = MarketStructure.UNKNOWN
        df['higher_high'] = False
        df['lower_low'] = False
        
        # Look for higher highs and lower lows
        for i in range(2, len(df)):
            # Check for higher high
            if df['high'].iloc[i] > df['high'].iloc[i-1] > df['high'].iloc[i-2]:
                df.loc[df.index[i], 'higher_high'] = True
                
            # Check for lower low
            if df['low'].iloc[i] < df['low'].iloc[i-1] < df['low'].iloc[i-2]:
                df.loc[df.index[i], 'lower_low'] = True
        
        # Determine market structure
        for i in range(1, len(df)):
            if df['higher_high'].iloc[i] and df['higher_high'].iloc[i-1]:
                df.loc[df.index[i], 'market_structure'] = MarketStructure.UPTREND
            elif df['lower_low'].iloc[i] and df['lower_low'].iloc[i-1]:
                df.loc[df.index[i], 'market_structure'] = MarketStructure.DOWNTREND
            else:
                df.loc[df.index[i], 'market_structure'] = MarketStructure.RANGE
        
        # Clean up temporary columns
        df.drop(['higher_high', 'lower_low'], axis=1, inplace=True, errors='ignore')
        
        return df
    
    def _add_order_blocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify order blocks."""
        df = df.copy()
        
        # Initialize columns
        df['order_block_bullish'] = False
        df['order_block_bearish'] = False
        df['order_block_high'] = np.nan
        df['order_block_low'] = np.nan
        
        for i in range(1, len(df)):
            # Look for bullish order blocks (bearish candle followed by bullish candle)
            if (df['close'].iloc[i-1] < df['open'].iloc[i-1] and  # Bearish candle
                df['close'].iloc[i] > df['open'].iloc[i]):         # Bullish candle
                
                # The order block is the range of the bearish candle
                df.loc[df.index[i], 'order_block_bullish'] = True
                df.loc[df.index[i], 'order_block_high'] = df['open'].iloc[i-1]
                df.loc[df.index[i], 'order_block_low'] = df['close'].iloc[i-1]
            
            # Look for bearish order blocks (bullish candle followed by bearish candle)
            elif (df['close'].iloc[i-1] > df['open'].iloc[i-1] and  # Bullish candle
                  df['close'].iloc[i] < df['open'].iloc[i]):         # Bearish candle
                
                # The order block is the range of the bullish candle
                df.loc[df.index[i], 'order_block_bearish'] = True
                df.loc[df.index[i], 'order_block_high'] = df['close'].iloc[i-1]
                df.loc[df.index[i], 'order_block_low'] = df['open'].iloc[i-1]
        
        return df
    
    def _add_fair_value_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify Fair Value Gaps (FVG)."""
        df = df.copy()
        
        # Initialize columns
        df['fvg_bullish'] = False
        df['fvg_bearish'] = False
        df['fvg_high'] = np.nan
        df['fvg_low'] = np.nan
        
        fvg_min_size = self.config.get('smc.fvg_min_size', 0.0015)
        
        for i in range(2, len(df)):
            # Bullish FVG: Current low > previous high
            if df['low'].iloc[i] > df['high'].iloc[i-1]:
                fvg_size = (df['low'].iloc[i] - df['high'].iloc[i-1]) / df['close'].iloc[i-1]
                if fvg_size >= fvg_min_size:
                    df.loc[df.index[i], 'fvg_bullish'] = True
                    df.loc[df.index[i], 'fvg_high'] = df['low'].iloc[i]
                    df.loc[df.index[i], 'fvg_low'] = df['high'].iloc[i-1]
            
            # Bearish FVG: Current high < previous low
            elif df['high'].iloc[i] < df['low'].iloc[i-1]:
                fvg_size = (df['low'].iloc[i-1] - df['high'].iloc[i]) / df['close'].iloc[i-1]
                if fvg_size >= fvg_min_size:
                    df.loc[df.index[i], 'fvg_bearish'] = True
                    df.loc[df.index[i], 'fvg_high'] = df['low'].iloc[i-1]
                    df.loc[df.index[i], 'fvg_low'] = df['high'].iloc[i]
        
        return df
    
    def _add_liquidity_sweeps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify liquidity sweeps."""
        df = df.copy()
        
        # Initialize columns
        df['liquidity_sweep_bullish'] = False
        df['liquidity_sweep_bearish'] = False
        
        ls_lookback = self.config.get('smc.ls_lookback', 20)
        
        for i in range(ls_lookback, len(df)):
            # Look for bullish liquidity sweep (bearish wick)
            if (df['close'].iloc[i] > df['open'].iloc[i] and  # Bullish candle
                df['low'].iloc[i] < df['low'].iloc[i-ls_lookback:i].min()):  # New low
                
                df.loc[df.index[i], 'liquidity_sweep_bullish'] = True
            
            # Look for bearish liquidity sweep (bullish wick)
            elif (df['close'].iloc[i] < df['open'].iloc[i] and  # Bearish candle
                  df['high'].iloc[i] > df['high'].iloc[i-ls_lookback:i].max()):  # New high
                
                df.loc[df.index[i], 'liquidity_sweep_bearish'] = True
        
        return df
    
    def add_targets(self, df: pd.DataFrame, future_bars: int = 5) -> pd.DataFrame:
        """Add target variables for supervised learning.
        
        Args:
            df: DataFrame with OHLCV data and features
            future_bars: Number of bars in the future to predict
            
        Returns:
            DataFrame with target variables
        """
        if df.empty or len(df) < future_bars + 1:
            return df
            
        df = df.copy()
        
        # Future returns
        df['future_close'] = df['close'].shift(-future_bars)
        df['target_return'] = (df['future_close'] - df['close']) / df['close']
        
        # Binary classification: 1 if price goes up, 0 if down or same
        df['target_class'] = (df['target_return'] > 0).astype(int)
        
        # Multi-class classification: strong up, weak up, neutral, weak down, strong down
        df['target_class_5'] = pd.qcut(df['target_return'], 
                                      q=[0, 0.2, 0.4, 0.6, 0.8, 1.0], 
                                      labels=[0, 1, 2, 3, 4])
        
        # Drop the last 'future_bars' rows as they won't have target values
        df = df.iloc[:-future_bars] if future_bars > 0 else df
        
        return df


def prepare_features(df: pd.DataFrame, add_targets: bool = True) -> pd.DataFrame:
    """Prepare features for machine learning.
    
    Args:
        df: DataFrame with OHLCV data
        add_targets: Whether to add target variables
        
    Returns:
        DataFrame with features and optionally targets
    """
    if df.empty:
        return df
    
    # Initialize feature engineer
    fe = FeatureEngineer()
    
    # Add technical indicators
    df = fe.add_technical_indicators(df)
    
    # Add SMC features
    df = fe.add_smc_features(df)
    
    # Add targets if requested
    if add_targets:
        df = fe.add_targets(df)
    
    # Drop rows with NaN values that might have been created by indicators
    df = df.dropna()
    
    return df

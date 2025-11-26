import pandas as pd
import numpy as np
from typing import Optional, Tuple, List

class SMCFeatures:
    """
    A class to compute Smart Money Concepts (SMC) features for price action analysis.
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the SMCFeatures calculator.
        
        Args:
            data (pd.DataFrame): DataFrame with OHLCV data and datetime index
        """
        self.data = data.copy()
        self._validate_data()
    
    def _validate_data(self) -> None:
        """Validate that the input data has the required columns."""
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing = [col for col in required_columns if col not in self.data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    
    def add_basic_features(self) -> pd.DataFrame:
        """
        Add basic price action features.
        
        Returns:
            pd.DataFrame: DataFrame with added features
        """
        df = self.data.copy()
        
        # Price changes
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Volatility
        df['ATR'] = self._calculate_atr(window=14)
        df['Volatility'] = df['Returns'].rolling(window=20).std() * np.sqrt(252)  # Annualized
        
        # Volume features
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        self.data = df
        return df
    
    def add_smc_features(self, swing_window: int = 10) -> pd.DataFrame:
        """
        Add Smart Money Concepts features.
        
        Args:
            swing_window (int): Window size for swing high/low detection
            
        Returns:
            pd.DataFrame: DataFrame with added SMC features
        """
        df = self.data.copy()
        
        # 1. Swing Highs and Lows
        df['Swing_High'] = df['High'].rolling(window=swing_window, center=True).apply(
            lambda x: 1 if x[swing_window//2] == max(x) else 0, raw=True)
        df['Swing_Low'] = df['Low'].rolling(window=swing_window, center=True).apply(
            lambda x: 1 if x[swing_window//2] == min(x) else 0, raw=True)
        
        # 2. Market Structure (Higher Highs/Lower Lows)
        df['HH'] = ((df['High'] > df['High'].shift(1)) & 
                    (df['High'] > df['High'].shift(-1))).astype(int)
        df['LL'] = ((df['Low'] < df['Low'].shift(1)) & 
                   (df['Low'] < df['Low'].shift(-1))).astype(int)
        
        # 3. Fair Value Gaps (FVG)
        df['Bullish_FVG'] = self._detect_bullish_fvg()
        df['Bearish_FVG'] = self._detect_bearish_fvg()
        
        # 4. Liquidity Pools (simplified as support/resistance zones)
        df = self._identify_liquidity_pools(df)
        
        # 5. Order Blocks (simplified)
        df = self._identify_order_blocks(df)
        
        self.data = df
        return df
    
    def _calculate_atr(self, window: int = 14) -> pd.Series:
        """Calculate Average True Range (ATR)."""
        high = self.data['High']
        low = self.data['Low']
        close = self.data['Close']
        
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=window).mean()
        
        return atr
    
    def _detect_bullish_fvg(self) -> pd.Series:
        """Detect Bullish Fair Value Gaps."""
        df = self.data
        # A bullish FVG occurs when the current high is below the previous low
        fvg = ((df['Low'].shift(1) > df['High']) & 
               (df['Low'].shift(1) < df['High'].shift(2))).astype(int)
        return fvg
    
    def _detect_bearish_fvg(self) -> pd.Series:
        """Detect Bearish Fair Value Gaps."""
        df = self.data
        # A bearish FVG occurs when the current low is above the previous high
        fvg = ((df['High'].shift(1) < df['Low']) & 
               (df['High'].shift(1) > df['Low'].shift(2))).astype(int)
        return fvg
    
    def _identify_liquidity_pools(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Identify potential liquidity pools as support/resistance zones."""
        # Simple implementation using recent highs and lows
        df['Resistance'] = df['High'].rolling(window=window).max()
        df['Support'] = df['Low'].rolling(window=window).min()
        
        # Identify when price is near support or resistance
        atr = self._calculate_atr(window=14)
        df['Near_Support'] = (df['Low'] <= df['Support'] + atr * 0.5).astype(int)
        df['Near_Resistance'] = (df['High'] >= df['Resistance'] - atr * 0.5).astype(int)
        
        return df
    
    def _identify_order_blocks(self, df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
        """Identify potential order blocks (simplified)."""
        # Bullish order block: strong down candle followed by up move
        df['Bullish_OB'] = ((df['Close'] < df['Open'].shift(1)) &  # Previous candle was down
                           (df['Close'] > df['Open']) &  # Current candle is up
                           (df['Volume'] > df['Volume'].rolling(window).mean())).astype(int)
        
        # Bearish order block: strong up candle followed by down move
        df['Bearish_OB'] = ((df['Close'] > df['Open'].shift(1)) &  # Previous candle was up
                           (df['Close'] < df['Open']) &  # Current candle is down
                           (df['Volume'] > df['Volume'].rolling(window).mean())).astype(int)
        
        return df
    
    def add_target(self, forward_bars: int = 1, threshold: float = 0.001) -> pd.DataFrame:
        """
        Add target variable for prediction (1 for up, 0 for down).
        
        Args:
            forward_bars (int): Number of bars ahead to predict
            threshold (float): Minimum price change to consider it a valid move
            
        Returns:
            pd.DataFrame: DataFrame with target column added
        """
        df = self.data.copy()
        
        # Calculate future return
        future_return = df['Close'].pct_change(forward_bars).shift(-forward_bars)
        
        # Create binary target (1 for up, 0 for down, NaN for no clear move)
        df['Target'] = np.where(
            future_return > threshold, 1,
            np.where(future_return < -threshold, 0, np.nan)
        )
        
        # Forward fill the last few NaNs at the end of the series
        df['Target'] = df['Target'].ffill()
        
        self.data = df
        return df

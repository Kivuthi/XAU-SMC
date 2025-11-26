"""Smart Money Concepts (SMC) trading strategy implementation."""
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import logging
from datetime import datetime

from ..config import get_config

logger = logging.getLogger(__name__)

class TradeDirection(Enum):
    """Trade direction enum."""
    LONG = auto()
    SHORT = auto()

@dataclass
class OrderBlock:
    """Represents an order block in the market."""
    high: float
    low: float
    is_bullish: bool
    timestamp: datetime
    strength: float = 1.0
    
    def is_valid(self, current_price: float, atr: float) -> bool:
        """Check if the order block is still valid."""
        if self.is_bullish:
            return current_price > self.low - (atr * 0.5)  # Allow some wiggle room
        else:
            return current_price < self.high + (atr * 0.5)

@dataclass
class FairValueGap:
    """Represents a Fair Value Gap (FVG) in the market."""
    high: float
    low: float
    is_bullish: bool
    timestamp: datetime
    filled: bool = False
    
    def is_price_in_fvg(self, price: float) -> bool:
        """Check if price is within the FVG."""
        return self.low <= price <= self.high

@dataclass
class MarketStructure:
    """Represents the current market structure."""
    trend: str  # 'uptrend', 'downtrend', 'range'
    higher_highs: bool
    higher_lows: bool
    lower_highs: bool
    lower_lows: bool
    
    def is_uptrend(self) -> bool:
        """Check if market is in an uptrend."""
        return self.trend == 'uptrend' and self.higher_highs and self.higher_lows
    
    def is_downtrend(self) -> bool:
        """Check if market is in a downtrend."""
        return self.trend == 'downtrend' and self.lower_highs and self.lower_lows
    
    def is_ranging(self) -> bool:
        """Check if market is ranging."""
        return self.trend == 'range' or not (self.is_uptrend() or self.is_downtrend())

class SMCStrategy:
    """Implements Smart Money Concepts trading strategy."""
    
    def __init__(self):
        self.config = get_config()
        self.order_blocks: List[OrderBlock] = []
        self.fair_value_gaps: List[FairValueGap] = []
        self.market_structure = MarketStructure(
            trend='range',
            higher_highs=False,
            higher_lows=False,
            lower_highs=False,
            lower_lows=False
        )
        self.previous_high = None
        self.previous_low = None
        self.previous_close = None
        
        # Strategy parameters
        self.ob_lookback = self.config.get('smc.ob_lookback', 20)
        self.fvg_lookback = self.config.get('smc.fvg_lookback', 5)
        self.ob_min_strength = self.config.get('smc.ob_min_strength', 2)
        self.fvg_min_size = self.config.get('smc.fvg_min_size', 0.0015)
        self.mss_confirmation_bars = self.config.get('smc.mss_confirmation_bars', 3)
        self.ls_lookback = self.config.get('smc.ls_lookback', 20)
    
    def analyze(self, df: pd.DataFrame) -> Dict:
        """Analyze the market and generate trading signals.
        
        Args:
            df: DataFrame with OHLCV data and indicators
            
        Returns:
            Dictionary containing trading signals and analysis
        """
        if df.empty:
            return {}
        
        # Get the latest bar
        latest = df.iloc[-1]
        
        # Update market structure
        self._update_market_structure(df)
        
        # Detect order blocks
        self._detect_order_blocks(df)
        
        # Detect fair value gaps
        self._detect_fair_value_gaps(df)
        
        # Generate signals
        signals = self._generate_signals(df)
        
        return {
            'timestamp': latest.name,
            'price': latest['close'],
            'market_structure': self.market_structure,
            'signals': signals,
            'order_blocks': [{
                'high': ob.high,
                'low': ob.low,
                'is_bullish': ob.is_bullish,
                'timestamp': ob.timestamp,
                'strength': ob.strength
            } for ob in self.order_blocks[-5:]],  # Return last 5 order blocks
            'fair_value_gaps': [{
                'high': fvg.high,
                'low': fvg.low,
                'is_bullish': fvg.is_bullish,
                'timestamp': fvg.timestamp,
                'filled': fvg.filled
            } for fvg in self.fair_value_gaps[-5:]]  # Return last 5 FVGs
        }
    
    def _update_market_structure(self, df: pd.DataFrame):
        """Update market structure based on price action."""
        if len(df) < self.mss_confirmation_bars + 1:
            return
        
        # Get recent highs and lows
        highs = df['high'].iloc[-self.mss_confirmation_bars-1:]
        lows = df['low'].iloc[-self.mss_confirmation_bars-1:]
        
        # Check for higher highs and lower lows
        higher_high = all(highs.iloc[i+1] > highs.iloc[i] for i in range(len(highs)-1))
        lower_high = all(highs.iloc[i+1] < highs.iloc[i] for i in range(len(highs)-1))
        higher_low = all(lows.iloc[i+1] > lows.iloc[i] for i in range(len(lows)-1))
        lower_low = all(lows.iloc[i+1] < lows.iloc[i] for i in range(len(lows)-1))
        
        # Determine trend
        if higher_high and higher_low:
            self.market_structure.trend = 'uptrend'
        elif lower_high and lower_low:
            self.market_structure.trend = 'downtrend'
        else:
            self.market_structure.trend = 'range'
        
        # Update structure flags
        self.market_structure.higher_highs = higher_high
        self.market_structure.lower_highs = lower_high
        self.market_structure.higher_lows = higher_low
        self.market_structure.lower_lows = lower_low
    
    def _detect_order_blocks(self, df: pd.DataFrame):
        """Detect order blocks in the price action."""
        if len(df) < 2:
            return
        
        # Look for bullish order blocks (bearish candle followed by bullish candle)
        if (df['close'].iloc[-2] < df['open'].iloc[-2] and  # Bearish candle
            df['close'].iloc[-1] > df['open'].iloc[-1]):     # Bullish candle
            
            ob = OrderBlock(
                high=df['open'].iloc[-2],
                low=df['close'].iloc[-2],
                is_bullish=True,
                timestamp=df.index[-1],
                strength=1.0
            )
            self._add_order_block(ob)
        
        # Look for bearish order blocks (bullish candle followed by bearish candle)
        elif (df['close'].iloc[-2] > df['open'].iloc[-2] and  # Bullish candle
              df['close'].iloc[-1] < df['open'].iloc[-1]):     # Bearish candle
            
            ob = OrderBlock(
                high=df['close'].iloc[-2],
                low=df['open'].iloc[-2],
                is_bullish=False,
                timestamp=df.index[-1],
                strength=1.0
            )
            self._add_order_block(ob)
    
    def _add_order_block(self, order_block: OrderBlock):
        """Add an order block to the list if it's valid and not a duplicate."""
        # Check if a similar order block already exists
        for ob in self.order_blocks:
            if (abs(ob.high - order_block.high) / order_block.high < 0.001 and
                abs(ob.low - order_block.low) / order_block.low < 0.001 and
                ob.is_bullish == order_block.is_bullish):
                # Update strength if it's a retest
                ob.strength += 0.5
                return
        
        # Add new order block
        self.order_blocks.append(order_block)
        
        # Keep only the most recent order blocks
        if len(self.order_blocks) > self.ob_lookback:
            self.order_blocks = self.order_blocks[-self.ob_lookback:]
    
    def _detect_fair_value_gaps(self, df: pd.DataFrame):
        """Detect Fair Value Gaps in the price action."""
        if len(df) < 3:
            return
        
        current_low = df['low'].iloc[-1]
        current_high = df['high'].iloc[-1]
        prev_high = df['high'].iloc[-2]
        prev_low = df['low'].iloc[-2]
        
        # Bullish FVG: Current low > previous high
        if current_low > prev_high:
            fvg = FairValueGap(
                high=current_low,
                low=prev_high,
                is_bullish=True,
                timestamp=df.index[-1]
            )
            self._add_fair_value_gap(fvg)
        
        # Bearish FVG: Current high < previous low
        elif current_high < prev_low:
            fvg = FairValueGap(
                high=prev_low,
                low=current_high,
                is_bullish=False,
                timestamp=df.index[-1]
            )
            self._add_fair_value_gap(fvg)
        
        # Check if any FVGs have been filled
        self._check_fvg_fills(df)
    
    def _add_fair_value_gap(self, fvg: FairValueGap):
        """Add a Fair Value Gap to the list if it's valid and not a duplicate."""
        # Check if a similar FVG already exists
        for existing in self.fair_value_gaps:
            if (abs(existing.high - fvg.high) / fvg.high < 0.001 and
                abs(existing.low - fvg.low) / fvg.low < 0.001 and
                existing.is_bullish == fvg.is_bullish):
                return
        
        # Add new FVG
        self.fair_value_gaps.append(fvg)
        
        # Keep only the most recent FVGs
        if len(self.fair_value_gaps) > self.fvg_lookback:
            self.fair_value_gaps = self.fair_value_gaps[-self.fvg_lookback:]
    
    def _check_fvg_fills(self, df: pd.DataFrame):
        """Check if any Fair Value Gaps have been filled."""
        current_price = df['close'].iloc[-1]
        
        for fvg in self.fair_value_gaps:
            if not fvg.filled and fvg.low <= current_price <= fvg.high:
                fvg.filled = True
    
    def _generate_signals(self, df: pd.DataFrame) -> Dict:
        """Generate trading signals based on SMC analysis."""
        signals = {
            'long': False,
            'short': False,
            'long_conditions': [],
            'short_conditions': [],
            'entry_price': None,
            'stop_loss': None,
            'take_profit': None,
            'confidence': 0.0
        }
        
        if df.empty or len(df) < 2:
            return signals
        
        current = df.iloc[-1]
        previous = df.iloc[-2]
        atr = current['atr']
        
        # Check for long signals
        long_conditions = []
        
        # 1. Check for bullish order block test
        for ob in self.order_blocks:
            if ob.is_bullish and ob.is_valid(current['close'], atr):
                if ob.low <= current['low'] <= ob.high:
                    long_conditions.append('bullish_order_block')
        
        # 2. Check for FVG fills
        for fvg in self.fair_value_gaps:
            if fvg.is_bullish and fvg.filled and fvg.timestamp == df.index[-1]:
                long_conditions.append('bullish_fvg_filled')
        
        # 3. Check for market structure shift to uptrend
        if (self.market_structure.is_uptrend() and 
            current['close'] > previous['high'] and
            current['volume'] > current['volume_sma'] if 'volume_sma' in current else True):
            long_conditions.append('market_structure_uptrend')
        
        # Check for short signals
        short_conditions = []
        
        # 1. Check for bearish order block test
        for ob in self.order_blocks:
            if not ob.is_bullish and ob.is_valid(current['close'], atr):
                if ob.low <= current['high'] <= ob.high:
                    short_conditions.append('bearish_order_block')
        
        # 2. Check for FVG fills
        for fvg in self.fair_value_gaps:
            if not fvg.is_bullish and fvg.filled and fvg.timestamp == df.index[-1]:
                short_conditions.append('bearish_fvg_filled')
        
        # 3. Check for market structure shift to downtrend
        if (self.market_structure.is_downtrend() and 
            current['close'] < previous['low'] and
            current['volume'] > current['volume_sma'] if 'volume_sma' in current else True):
            short_conditions.append('market_structure_downtrend')
        
        # Generate signals based on conditions
        if len(long_conditions) >= 2:  # Require at least 2 confirmations
            signals['long'] = True
            signals['long_conditions'] = long_conditions
            signals['entry_price'] = current['close']
            signals['stop_loss'] = min(current['low'], previous['low']) - (atr * 0.5)
            signals['take_profit'] = current['close'] + (2 * (current['close'] - signals['stop_loss']))
            signals['confidence'] = min(1.0, len(long_conditions) * 0.3)  # Scale confidence with # of conditions
        
        elif len(short_conditions) >= 2:  # Require at least 2 confirmations
            signals['short'] = True
            signals['short_conditions'] = short_conditions
            signals['entry_price'] = current['close']
            signals['stop_loss'] = max(current['high'], previous['high']) + (atr * 0.5)
            signals['take_profit'] = current['close'] - (2 * (signals['stop_loss'] - current['close']))
            signals['confidence'] = min(1.0, len(short_conditions) * 0.3)  # Scale confidence with # of conditions
        
        return signals


def backtest_strategy(df: pd.DataFrame, initial_balance: float = 10000.0, 
                     risk_per_trade: float = 0.01) -> Dict:
    """Backtest the SMC strategy on historical data.
    
    Args:
        df: DataFrame with OHLCV data and indicators
        initial_balance: Starting account balance
        risk_per_trade: Percentage of account to risk per trade
        
    Returns:
        Dictionary with backtest results
    """
    if df.empty:
        return {}
    
    strategy = SMCStrategy()
    balance = initial_balance
    position = None
    entry_price = None
    stop_loss = None
    take_profit = None
    trades = []
    
    for i in range(1, len(df)):
        current = df.iloc[i]
        previous = df.iloc[i-1]
        
        # Analyze current market
        analysis = strategy.analyze(df.iloc[:i+1])
        
        # Check for exit conditions
        if position == 'long':
            if current['low'] <= stop_loss:
                # Stop loss hit
                pnl = (stop_loss - entry_price) / entry_price * (balance * risk_per_trade * 10)  # 10x leverage
                balance += pnl
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': df.index[i],
                    'direction': 'long',
                    'entry_price': entry_price,
                    'exit_price': stop_loss,
                    'pnl': pnl,
                    'balance': balance,
                    'stop_loss': True
                })
                position = None
                entry_price = None
                stop_loss = None
                take_profit = None
            elif current['high'] >= take_profit:
                # Take profit hit
                pnl = (take_profit - entry_price) / entry_price * (balance * risk_per_trade * 10)  # 10x leverage
                balance += pnl
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': df.index[i],
                    'direction': 'long',
                    'entry_price': entry_price,
                    'exit_price': take_profit,
                    'pnl': pnl,
                    'balance': balance,
                    'take_profit': True
                })
                position = None
                entry_price = None
                stop_loss = None
                take_profit = None
        
        elif position == 'short':
            if current['high'] >= stop_loss:
                # Stop loss hit
                pnl = (entry_price - stop_loss) / entry_price * (balance * risk_per_trade * 10)  # 10x leverage
                balance += pnl
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': df.index[i],
                    'direction': 'short',
                    'entry_price': entry_price,
                    'exit_price': stop_loss,
                    'pnl': pnl,
                    'balance': balance,
                    'stop_loss': True
                })
                position = None
                entry_price = None
                stop_loss = None
                take_profit = None
            elif current['low'] <= take_profit:
                # Take profit hit
                pnl = (entry_price - take_profit) / entry_price * (balance * risk_per_trade * 10)  # 10x leverage
                balance += pnl
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': df.index[i],
                    'direction': 'short',
                    'entry_price': entry_price,
                    'exit_price': take_profit,
                    'pnl': pnl,
                    'balance': balance,
                    'take_profit': True
                })
                position = None
                entry_price = None
                stop_loss = None
                take_profit = None
        
        # Check for new entry signals if not in a position
        if position is None and 'signals' in analysis:
            signals = analysis['signals']
            
            if signals['long'] and len(signals['long_conditions']) >= 2:
                position = 'long'
                entry_price = signals['entry_price']
                stop_loss = signals['stop_loss']
                take_profit = signals['take_profit']
                entry_time = df.index[i]
                
            elif signals['short'] and len(signals['short_conditions']) >= 2:
                position = 'short'
                entry_price = signals['entry_price']
                stop_loss = signals['stop_loss']
                take_profit = signals['take_profit']
                entry_time = df.index[i]
    
    # Calculate performance metrics
    total_trades = len(trades)
    winning_trades = len([t for t in trades if t['pnl'] > 0])
    losing_trades = total_trades - winning_trades
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    total_return = balance - initial_balance
    roi = (balance / initial_balance - 1) * 100
    
    # Calculate drawdown
    max_balance = initial_balance
    max_drawdown = 0
    
    for trade in trades:
        if trade['balance'] > max_balance:
            max_balance = trade['balance']
        else:
            drawdown = (max_balance - trade['balance']) / max_balance
            if drawdown > max_drawdown:
                max_drawdown = drawdown
    
    return {
        'initial_balance': initial_balance,
        'final_balance': balance,
        'total_return': total_return,
        'roi_percent': roi,
        'total_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'win_rate': win_rate,
        'max_drawdown': max_drawdown * 100,  # as percentage
        'trades': trades
    }

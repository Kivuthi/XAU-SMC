import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

class Backtester:
    """
    A class for backtesting trading strategies on historical data.
    """
    
    def __init__(self, initial_balance: float = 10000.0, commission: float = 0.001):
        """
        Initialize the backtester.
        
        Args:
            initial_balance (float): Initial account balance in base currency
            commission (float): Trading commission as a fraction of trade value
        """
        self.initial_balance = initial_balance
        self.commission = commission
        self.trades = []
        self.equity_curve = None
        self.results = None
        
    def run_backtest(
        self,
        data: pd.DataFrame,
        signals: pd.Series,
        price_col: str = 'Close',
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.04,
        position_size: float = 0.1,
        max_position_size: float = 0.2,
        use_trailing_stop: bool = False,
        trailing_stop_pct: float = 0.01,
        verbose: bool = False
    ) -> Dict[str, Any]:
        """
        Run a backtest on the given data with trading signals.
        
        Args:
            data: DataFrame with price data and features
            signals: Series of trading signals (1 for long, -1 for short, 0 for neutral)
            price_col: Name of the column with price data
            stop_loss_pct: Stop loss as a fraction of entry price
            take_profit_pct: Take profit as a fraction of entry price
            position_size: Fraction of equity to risk per trade
            max_position_size: Maximum position size as a fraction of equity
            use_trailing_stop: Whether to use a trailing stop
            trailing_stop_pct: Trailing stop distance as a fraction of price
            verbose: Whether to print trade details
            
        Returns:
            dict: Backtest results and performance metrics
        """
        # Initialize variables
        balance = self.initial_balance
        position = 0.0
        entry_price = 0.0
        stop_loss = 0.0
        take_profit = 0.0
        trailing_stop = 0.0
        in_position = False
        trade_id = 0
        
        # Create a copy of the data to avoid modifying the original
        df = data.copy()
        
        # Initialize results storage
        self.trades = []
        equity_curve = []
        
        # Main backtesting loop
        for i in range(1, len(df)):
            current_bar = df.iloc[i]
            prev_bar = df.iloc[i-1]
            current_price = current_bar[price_col]
            prev_signal = signals.iloc[i-1]
            
            # Record daily equity
            daily_equity = balance
            if in_position:
                if position > 0:  # Long position
                    daily_equity += position * (current_price - entry_price) / entry_price * balance
                else:  # Short position
                    daily_equity += abs(position) * (entry_price - current_price) / entry_price * balance
            equity_curve.append(daily_equity)
            
            # Check for exit conditions
            if in_position:
                pnl_pct = 0.0
                exit_reason = None
                
                # Check stop loss
                if (position > 0 and current_price <= stop_loss) or \
                   (position < 0 and current_price >= stop_loss):
                    exit_price = stop_loss
                    pnl_pct = (exit_price - entry_price) / entry_price * (1 if position > 0 else -1)
                    exit_reason = 'stop_loss'
                
                # Check take profit
                elif (position > 0 and current_price >= take_profit) or \
                     (position < 0 and current_price <= take_profit):
                    exit_price = take_profit
                    pnl_pct = (exit_price - entry_price) / entry_price * (1 if position > 0 else -1)
                    exit_reason = 'take_profit'
                
                # Check trailing stop
                elif use_trailing_stop and position > 0:
                    trailing_stop = max(trailing_stop, current_price * (1 - trailing_stop_pct))
                    if current_price <= trailing_stop:
                        exit_price = trailing_stop
                        pnl_pct = (exit_price - entry_price) / entry_price
                        exit_reason = 'trailing_stop'
                
                # Check end of data
                elif i == len(df) - 1:
                    exit_price = current_price
                    pnl_pct = (exit_price - entry_price) / entry_price * (1 if position > 0 else -1)
                    exit_reason = 'end_of_data'
                
                # Exit position if any condition is met
                if exit_reason is not None:
                    # Calculate trade results
                    trade_pnl = balance * position_size * pnl_pct
                    trade_commission = balance * position_size * self.commission * 2  # Entry and exit
                    trade_pnl_net = trade_pnl - trade_commission
                    balance += trade_pnl_net
                    
                    # Record trade
                    trade = {
                        'id': trade_id,
                        'entry_time': entry_time,
                        'exit_time': current_bar.name if hasattr(current_bar, 'name') else i,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'position_size': position_size,
                        'pnl_pct': pnl_pct * 100,  # as percentage
                        'pnl_net': trade_pnl_net,
                        'balance': balance,
                        'exit_reason': exit_reason,
                        'position_type': 'long' if position > 0 else 'short'
                    }
                    self.trades.append(trade)
                    trade_id += 1
                    
                    if verbose:
                        print(f"Exited {trade['position_type']} position: {trade}")
                    
                    # Reset position
                    in_position = False
                    position = 0.0
            
            # Check for new entry signals (only if not in a position)
            if not in_position and i < len(df) - 1:
                if prev_signal == 1:  # Long signal
                    entry_price = current_price
                    entry_time = current_bar.name if hasattr(current_bar, 'name') else i
                    position = position_size
                    stop_loss = entry_price * (1 - stop_loss_pct)
                    take_profit = entry_price * (1 + take_profit_pct)
                    trailing_stop = entry_price * (1 - trailing_stop_pct) if use_trailing_stop else 0.0
                    in_position = True
                    
                    if verbose:
                        print(f"Entered long at {entry_price:.2f}, SL: {stop_loss:.2f}, TP: {take_profit:.2f}")
                
                elif prev_signal == -1:  # Short signal
                    entry_price = current_price
                    entry_time = current_bar.name if hasattr(current_bar, 'name') else i
                    position = -position_size
                    stop_loss = entry_price * (1 + stop_loss_pct)
                    take_profit = entry_price * (1 - take_profit_pct)
                    in_position = True
                    
                    if verbose:
                        print(f"Entered short at {entry_price:.2f}, SL: {stop_loss:.2f}, TP: {take_profit:.2f}")
        
        # Calculate performance metrics
        self.equity_curve = pd.Series(equity_curve, index=df.index[1:])
        self.results = self._calculate_performance_metrics(df, self.trades)
        
        return self.results
    
    def _calculate_performance_metrics(
        self,
        data: pd.DataFrame,
        trades: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Calculate performance metrics from trades and equity curve."""
        if not trades:
            return {
                'total_return': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'avg_win': 0.0,
                'avg_loss': 0.0,
                'avg_trade': 0.0
            }
        
        # Convert trades to DataFrame for easier analysis
        trades_df = pd.DataFrame(trades)
        
        # Calculate basic metrics
        total_return = (self.equity_curve.iloc[-1] / self.initial_balance - 1) * 100  # as percentage
        returns = self.equity_curve.pct_change().dropna()
        
        # Calculate Sharpe ratio (annualized, assuming daily returns)
        risk_free_rate = 0.0  # Can be adjusted
        excess_returns = returns - risk_free_rate / 252  # 252 trading days per year
        sharpe_ratio = np.sqrt(252) * excess_returns.mean() / (returns.std() + 1e-8)
        
        # Calculate max drawdown
        rolling_max = self.equity_curve.cummax()
        drawdowns = (self.equity_curve - rolling_max) / rolling_max
        max_drawdown = drawdowns.min() * 100  # as percentage
        
        # Trade statistics
        winning_trades = trades_df[trades_df['pnl_net'] > 0]
        losing_trades = trades_df[trades_df['pnl_net'] < 0]
        total_trades = len(trades_df)
        win_rate = len(winning_trades) / total_trades * 100 if total_trades > 0 else 0
        
        avg_win = winning_trades['pnl_pct'].mean() if not winning_trades.empty else 0
        avg_loss = losing_trades['pnl_pct'].mean() if not losing_trades.empty else 0
        avg_trade = trades_df['pnl_pct'].mean() if not trades_df.empty else 0
        
        # Profit factor
        gross_profit = winning_trades['pnl_net'].sum()
        gross_loss = abs(losing_trades['pnl_net'].sum())
        profit_factor = gross_profit / (gross_loss + 1e-8)
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'avg_trade': avg_trade,
            'equity_curve': self.equity_curve,
            'trades': trades_df
        }
    
    def plot_equity_curve(self, save_path: Optional[str] = None) -> None:
        """Plot the equity curve."""
        if self.equity_curve is None or self.equity_curve.empty:
            print("No equity curve data available. Run backtest first.")
            return
        
        plt.figure(figsize=(12, 6))
        self.equity_curve.plot(title='Equity Curve', grid=True)
        plt.xlabel('Date')
        plt.ylabel('Equity')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_drawdown(self, save_path: Optional[str] = None) -> None:
        """Plot the drawdown curve."""
        if self.equity_curve is None or self.equity_curve.empty:
            print("No equity curve data available. Run backtest first.")
            return
        
        rolling_max = self.equity_curve.cummax()
        drawdown = (self.equity_curve - rolling_max) / rolling_max * 100  # as percentage
        
        plt.figure(figsize=(12, 4))
        drawdown.plot(title='Drawdown', color='red', alpha=0.7, grid=True)
        plt.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.1)
        plt.xlabel('Date')
        plt.ylabel('Drawdown (%)')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_trades(self, price_data: pd.Series, save_path: Optional[str] = None) -> None:
        """Plot the price chart with trade entries and exits."""
        if not self.trades:
            print("No trades to plot. Run backtest first.")
            return
        
        plt.figure(figsize=(14, 8))
        
        # Plot price
        price_data.plot(label='Price', alpha=0.7)
        
        # Plot trades
        trades_df = pd.DataFrame(self.trades)
        
        # Plot long entries and exits
        long_entries = trades_df[trades_df['position_type'] == 'long']
        if not long_entries.empty:
            plt.scatter(
                long_entries['entry_time'],
                long_entries['entry_price'],
                marker='^', color='green', s=100, label='Long Entry'
            )
            plt.scatter(
                long_entries['exit_time'],
                long_entries['exit_price'],
                marker='v', color='blue', s=100, label='Long Exit'
            )
        
        # Plot short entries and exits
        short_entries = trades_df[trades_df['position_type'] == 'short']
        if not short_entries.empty:
            plt.scatter(
                short_entries['entry_time'],
                short_entries['entry_price'],
                marker='v', color='red', s=100, label='Short Entry'
            )
            plt.scatter(
                short_entries['exit_time'],
                short_entries['exit_price'],
                marker='^', color='orange', s=100, label='Short Exit'
            )
        
        plt.title('Trades Overview')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self, save_dir: Optional[str] = None) -> Dict[str, Any]:
        """Generate a comprehensive backtest report."""
        if self.results is None:
            print("No backtest results available. Run backtest first.")
            return {}
        
        # Create report dictionary
        report = {
            'summary': {
                'initial_balance': self.initial_balance,
                'final_balance': self.equity_curve.iloc[-1] if self.equity_curve is not None else self.initial_balance,
                'total_return': self.results['total_return'],
                'annualized_return': self._calculate_annualized_return(),
                'sharpe_ratio': self.results['sharpe_ratio'],
                'max_drawdown': self.results['max_drawdown'],
                'win_rate': self.results['win_rate'],
                'profit_factor': self.results['profit_factor'],
                'total_trades': self.results['total_trades'],
                'winning_trades': self.results['winning_trades'],
                'losing_trades': self.results['losing_trades'],
                'avg_win': self.results['avg_win'],
                'avg_loss': self.results['avg_loss'],
                'avg_trade': self.results['avg_trade'],
                'expectancy': self._calculate_expectancy()
            },
            'trades': self.trades
        }
        
        # Save report to file if path is provided
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            report_path = os.path.join(save_dir, 'backtest_report.json')
            
            # Save summary to JSON
            import json
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            # Save trades to CSV
            trades_path = os.path.join(save_dir, 'trades.csv')
            trades_df = pd.DataFrame(self.trades)
            trades_df.to_csv(trades_path, index=False)
            
            # Save equity curve to CSV
            if self.equity_curve is not None:
                equity_path = os.path.join(save_dir, 'equity_curve.csv')
                self.equity_curve.to_csv(equity_path, header=['equity'])
            
            print(f"Report saved to {save_dir}")
        
        return report
    
    def _calculate_annualized_return(self) -> float:
        """Calculate annualized return from equity curve."""
        if self.equity_curve is None or len(self.equity_curve) < 2:
            return 0.0
        
        # Calculate total return
        total_return = self.equity_curve.iloc[-1] / self.initial_balance - 1.0
        
        # Calculate number of years in the backtest
        days = (self.equity_curve.index[-1] - self.equity_curve.index[0]).days
        years = max(days / 365.25, 1/365.25)  # At least one day
        
        # Annualize return
        annualized_return = (1.0 + total_return) ** (1.0 / years) - 1.0
        
        return annualized_return * 100  # as percentage
    
    def _calculate_expectancy(self) -> float:
        """Calculate the expectancy of the trading strategy."""
        if not self.trades:
            return 0.0
        
        trades_df = pd.DataFrame(self.trades)
        winning_trades = trades_df[trades_df['pnl_net'] > 0]
        losing_trades = trades_df[trades_df['pnl_net'] < 0]
        
        win_rate = len(winning_trades) / len(trades_df)
        avg_win = winning_trades['pnl_net'].mean() if not winning_trades.empty else 0
        avg_loss = abs(losing_trades['pnl_net'].mean()) if not losing_trades.empty else 0
        
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        return expectancy

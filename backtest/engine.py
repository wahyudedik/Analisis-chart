import pandas as pd
import numpy as np
import logging

class BacktestEngine:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.initial_capital = self.config['trading']['initial_capital']
        self.current_balance = self.initial_capital
        self.positions = []
        self.trades_history = []

    def run_backtest(self, historical_data, signals):
        """Simulates trading based on historical data and generated signals."""
        self.logger.info(f"Starting backtest with {len(historical_data)} data points")
        
        for i, (date, row) in enumerate(historical_data.iterrows()):
            # Find signal for current date
            signal = signals.get(date, None)
            if signal:
                self._process_signal(signal, row['Close'], date)
            
            # Check existing positions for SL/TP
            self._manage_positions(row['Low'], row['High'], date)
            
        return self._get_performance_metrics()

    def _process_signal(self, signal, current_price, date):
        """Executes a trade based on the signal."""
        action = signal.get('action', 'Hold')
        confidence = signal.get('confidence', 0)
        
        if action == "Buy" and confidence > 0.7:
            # Calculate position size
            size_pct = self.config['trading']['position_size_pct']
            investment = self.current_balance * size_pct
            shares = investment / current_price
            
            position = {
                "entry_date": date,
                "entry_price": current_price,
                "shares": shares,
                "stop_loss": signal.get('stop_loss'),
                "take_profit": signal.get('take_profit'),
                "type": "long"
            }
            self.positions.append(position)
            self.current_balance -= investment
            self.logger.info(f"Bought {shares:.2f} shares at {current_price} on {date}")
            
        elif action == "Sell" and len(self.positions) > 0:
            # Close all long positions (simplified logic)
            for pos in self.positions[:]:
                if pos['type'] == "long":
                    self._close_position(pos, current_price, date, "Signal Sell")

    def _manage_positions(self, low_price, high_price, date):
        """Checks for stop loss or take profit triggers."""
        for pos in self.positions[:]:
            if pos['type'] == "long":
                if low_price <= pos['stop_loss']:
                    self._close_position(pos, pos['stop_loss'], date, "Stop Loss")
                elif high_price >= pos['take_profit']:
                    self._close_position(pos, pos['take_profit'], date, "Take Profit")

    def _close_position(self, pos, exit_price, date, reason):
        """Closes a single position and updates history."""
        profit = (exit_price - pos['entry_price']) * pos['shares']
        self.current_balance += (exit_price * pos['shares'])
        
        trade_log = {
            "entry_date": pos['entry_date'],
            "exit_date": date,
            "entry_price": pos['entry_price'],
            "exit_price": exit_price,
            "profit": profit,
            "reason": reason
        }
        self.trades_history.append(trade_log)
        self.positions.remove(pos)
        self.logger.info(f"Closed position at {exit_price} on {date}. Profit: {profit:.2f}. Reason: {reason}")

    def _get_performance_metrics(self):
        """Calculates final backtest statistics."""
        df_history = pd.DataFrame(self.trades_history)
        if df_history.empty:
            return {"final_balance": self.current_balance, "total_profit": 0, "win_rate": 0}
            
        win_rate = (df_history['profit'] > 0).mean() * 100
        total_profit = df_history['profit'].sum()
        
        return {
            "initial_balance": self.initial_capital,
            "final_balance": self.current_balance,
            "total_profit": total_profit,
            "total_trades": len(df_history),
            "win_rate": f"{win_rate:.2f}%",
            "trades_log": df_history
        }

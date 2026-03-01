import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import logging

class Visualizer:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def plot_signals(self, price_data, signals, save_path="reports/analysis_plot.png"):
        """Plots price chart with entry/exit signals."""
        plt.figure(figsize=(14, 8))
        plt.plot(price_data.index, price_data['Close'], label='Close Price', color='blue', alpha=0.6)
        
        # Plot signals
        for date, signal in signals.items():
            if signal['action'] == "Buy":
                plt.scatter(date, price_data.loc[date, 'Close'], marker='^', color='green', label='Buy Signal', s=100)
            elif signal['action'] == "Sell":
                plt.scatter(date, price_data.loc[date, 'Close'], marker='v', color='red', label='Sell Signal', s=100)
        
        plt.title(f"Trading Analysis - {self.config['trading']['symbol']}")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True)
        
        plt.savefig(save_path)
        plt.close()
        self.logger.info(f"Plot saved to {save_path}")

    def plot_backtest_results(self, trades_history, save_path="reports/backtest_results.png"):
        """Plots the cumulative profit from backtesting."""
        if trades_history.empty:
            self.logger.warning("No trades history to plot")
            return
            
        trades_history['cumulative_profit'] = trades_history['profit'].cumsum()
        plt.figure(figsize=(12, 6))
        plt.plot(trades_history['exit_date'], trades_history['cumulative_profit'], marker='o', color='purple')
        
        plt.title("Cumulative Profit Growth")
        plt.xlabel("Exit Date")
        plt.ylabel("Profit")
        plt.grid(True)
        
        plt.savefig(save_path)
        plt.close()
        self.logger.info(f"Backtest results plot saved to {save_path}")

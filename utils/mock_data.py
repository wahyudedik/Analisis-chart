import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

def generate_mock_chart(output_path="data/raw/chart_test.png"):
    """Generates a synthetic candlestick-like chart for testing."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create synthetic price data
    np.random.seed(42)
    periods = 50
    close_prices = 100 + np.cumsum(np.random.randn(periods))
    high_prices = close_prices + np.random.uniform(0.5, 2.0, periods)
    low_prices = close_prices - np.random.uniform(0.5, 2.0, periods)
    open_prices = close_prices - np.random.randn(periods)
    
    plt.figure(figsize=(10, 6))
    plt.plot(close_prices, label='Close Price', color='blue', linewidth=2)
    plt.fill_between(range(periods), low_prices, high_prices, color='gray', alpha=0.3)
    plt.title("Synthetic Trading Chart for Testing")
    plt.xlabel("Time Periods")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(output_path)
    plt.close()
    return output_path, close_prices

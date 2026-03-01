import yaml
import logging
import pandas as pd
import numpy as np
from core.image_processor import ImageProcessor
from core.time_series_model import TimeSeriesAnalyzer
from core.ollama_client import OllamaClient
from core.signal_generator import SignalGenerator
from backtest.engine import BacktestEngine
from utils.logger import setup_logger
from utils.visualizer import Visualizer
from utils.exporter import Exporter
import os

class TradingSystem:
    def __init__(self, config_path="config/config.yaml"):
        self.config = self._load_config(config_path)
        self.logger = setup_logger(self.config['paths']['logs'])
        
        # Initialize components
        self.img_processor = ImageProcessor(self.config)
        self.ts_analyzer = TimeSeriesAnalyzer(self.config)
        self.ollama_client = OllamaClient(self.config)
        self.signal_gen = SignalGenerator(self.config, self.img_processor, self.ts_analyzer, self.ollama_client)
        self.backtester = BacktestEngine(self.config)
        self.visualizer = Visualizer(self.config)
        self.exporter = Exporter(self.config)

    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    def run_analysis(self, image_path, price_history):
        """Runs the complete analysis pipeline for a single chart image."""
        self.logger.info(f"Starting analysis for {image_path}")
        
        # Generate signal
        result = self.signal_gen.generate_signal(image_path, price_history)
        if not result:
            self.logger.error("Analysis failed to generate a result")
            return None
            
        self.logger.info(f"Analysis complete: {result['signal']['action']} with {result['signal']['confidence']*100:.1f}% confidence")
        return result

    def backtest_strategy(self, historical_df, image_folder):
        """Runs a backtest across multiple images and historical data."""
        signals = {}
        # Simulate signal generation for historical data
        # In a real system, you would iterate through historical images
        for date in historical_df.index:
            # Mocking signal generation for each date
            # This would normally call run_analysis for the corresponding image
            mock_price_history = historical_df.loc[:date, 'Close'].tail(30).values
            # Assume image exists for this date
            img_name = f"{date.strftime('%Y%m%d')}.png"
            img_path = os.path.join(image_folder, img_name)
            
            if os.path.exists(img_path):
                analysis_result = self.run_analysis(img_path, mock_price_history)
                if analysis_result:
                    signals[date] = analysis_result['signal']
        
        metrics = self.backtester.run_backtest(historical_df, signals)
        
        # Export results
        self.exporter.export_to_excel(metrics['trades_log'])
        self.exporter.export_to_pdf(metrics)
        self.visualizer.plot_backtest_results(metrics['trades_log'])
        
        return metrics

if __name__ == "__main__":
    # Example usage
    system = TradingSystem()
    
    # Create mock historical data for demonstration
    dates = pd.date_range(start="2024-01-01", periods=100, freq='D')
    close_prices = 100 + np.cumsum(np.random.randn(100))
    mock_df = pd.DataFrame({'Close': close_prices, 'High': close_prices + 2, 'Low': close_prices - 2}, index=dates)
    
    # In practice, you would provide a path to real images
    # result = system.run_analysis("data/raw/chart_20240101.png", mock_df['Close'].tail(30).values)
    # print(result)
    print("Sistem analisis perdagangan siap digunakan.")

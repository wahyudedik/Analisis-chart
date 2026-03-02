import yaml
import logging
import pandas as pd
import numpy as np
from core.image_processor import ImageProcessor
from core.time_series_model import TimeSeriesAnalyzer
from core.ollama_client import OllamaClient
from core.gemini_client import GeminiClient
from core.ml_manager import MLDataManager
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
        self.gemini_client = GeminiClient(self.config)
        self.ml_manager = MLDataManager(self.config)
        self.signal_gen = SignalGenerator(self.config, self.img_processor, self.ts_analyzer, self.ollama_client, self.gemini_client)
        self.backtester = BacktestEngine(self.config)
        self.visualizer = Visualizer(self.config)
        self.exporter = Exporter(self.config)

    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    def run_analysis(self, image_path, price_history, user_type="potential", use_gemini=True):
        """Runs the complete analysis pipeline for a single chart image."""
        self.logger.info(f"Starting analysis for {image_path} with user_type {user_type} (Gemini: {use_gemini})")
        
        # Generate signal
        result = self.signal_gen.generate_signal(image_path, price_history, user_type, use_gemini)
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

from utils.mock_data import generate_mock_chart
import os

if __name__ == "__main__":
    # Example usage
    system = TradingSystem()
    
    # 1. Look for real chart images in data/raw first
    raw_dir = system.config['paths']['raw_data']
    image_files = [f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg')) and f != 'chart_test.png']
    
    if image_files:
        print(f"\n[+] Ditemukan {len(image_files)} gambar chart asli di {raw_dir}:")
        img_name = image_files[0] # Use the first one found
        img_path = os.path.join(raw_dir, img_name)
        
        # For real charts, we use the price history from the backtest engine if available, 
        # or just some dummy recent prices for analysis
        mock_prices = [100 + i + np.random.randn() for i in range(50)] # Placeholder history
        print(f"[1/3] Menggunakan gambar asli: {img_path}")
    else:
        # No real images found, generate mock for demonstration
        print("\n[!] Tidak ada gambar chart di folder data/raw. Menyiapkan data mock untuk demonstrasi...")
        img_path = os.path.join(raw_dir, "chart_test.png")
        _, mock_prices = generate_mock_chart(img_path)
        print(f"[1/3] Menggunakan data mock: {img_path}")
    
    # 2. Run analysis
    print(f"[2/3] Menganalisis chart: {img_path}")
    result = system.run_analysis(img_path, mock_prices)
    
    if result:
        print("\n[3/3] Hasil Analisis:")
        signal = result['signal']
        print(f"  Signal      : {signal['action']}")
        print(f"  Confidence  : {signal['confidence']*100:.1f}%")
        print(f"  Entry Price : {signal.get('entry_price', 'N/A')}")
        print(f"  Stop Loss   : {signal.get('stop_loss', 'N/A')}")
        print(f"  Take Profit : {signal.get('take_profit', 'N/A')}")
        print(f"  Rationale   : {signal.get('rationale', 'N/A')}")
        print(f"  AI Analysis : {result['analysis'][:150]}...")
    else:
        print("\n[!] Analisis gagal. Cek logs di logs/trading.log")
    
    print("\nSistem analisis perdagangan siap digunakan.")

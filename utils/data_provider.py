import yfinance as yf
import pandas as pd
import logging
from datetime import datetime, timedelta

class DataProvider:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def fetch_stock_data(self, symbol, period="5y", interval="1d"):
        """
        Fetches historical data from Yahoo Finance.
        For IDX stocks, append '.JK' (e.g., 'BBCA.JK').
        """
        try:
            if not symbol.endswith(".JK") and len(symbol) <= 4:
                symbol = f"{symbol}.JK"
            
            self.logger.info(f"Fetching data for {symbol} with period {period}")
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                self.logger.warning(f"No data found for symbol {symbol}")
                return None
                
            return df
        except Exception as e:
            self.logger.error(f"Error fetching data for {symbol}: {e}")
            return None

    def get_realtime_price(self, symbol):
        """Gets the most recent price for a symbol."""
        df = self.fetch_stock_data(symbol, period="1d", interval="1m")
        if df is not None and not df.empty:
            return df['Close'].iloc[-1]
        return None

    @staticmethod
    def get_idx_symbols():
        """Returns a list of common IDX stock symbols for demonstration."""
        return ["ARII", "BBCA", "BBRI", "TLKM", "ASII", "UNVR", "GOTO", "BMRI", "BBNI", "ADRO", "PGAS", "ANTM", "ADMR"]

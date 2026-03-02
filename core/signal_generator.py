import numpy as np
import logging
import pandas as pd
import pandas_ta as ta
import os

class SignalGenerator:
    def __init__(self, config, image_processor, ts_analyzer, ollama_client, gemini_client=None):
        self.config = config
        self.image_processor = image_processor
        self.ts_analyzer = ts_analyzer
        self.ollama_client = ollama_client
        self.gemini_client = gemini_client
        self.logger = logging.getLogger(__name__)

    def generate_signal(self, image_path, price_history, user_type="potential", use_gemini=True):
        """
        Generates a trading signal by combining CNN, LSTM, Indicators, and AI (Gemini or Ollama).
        user_type: "potential" (belum punya saham) or "existing" (sudah punya saham)
        """
        try:
            # Check if price_history is a numpy array, convert to pandas Series
            if isinstance(price_history, (list, np.ndarray)):
                df = pd.DataFrame(price_history, columns=['Close'])
            else:
                df = price_history.copy()
                
            # 1. Technical Indicators Calculation
            df.ta.macd(append=True)
            df.ta.rsi(append=True)
            df.ta.bbands(append=True)
            
            # 2. LSTM Price Prediction (Internal model consistency)
            predicted_price = self.ts_analyzer.predict_next_price(df['Close'].values)
            current_price = df['Close'].iloc[-1]
            price_change_pct = (predicted_price - current_price) / current_price
            
            # 3. AI Vision Analysis (Gemini preferred if enabled)
            ai_analysis = ""
            structured_rec = None
            detected_symbol = "Unknown"
            company_name = "Unknown"
            chart_timeframe = "1d"
            
            if image_path and os.path.exists(image_path):
                if use_gemini and self.gemini_client:
                    ai_analysis = self.gemini_client.analyze_chart(image_path)
                    structured_rec = self.gemini_client.get_structured_recommendation(ai_analysis)
                    self.logger.info("Used Gemini for analysis")
                else:
                    ai_analysis = self.ollama_client.analyze_chart(image_path)
                    structured_rec = self.ollama_client.get_structured_recommendation(ai_analysis)
                    self.logger.info("Used Ollama for analysis")
                
                if structured_rec:
                    detected_symbol = structured_rec.get('symbol', 'Unknown')
                    company_name = structured_rec.get('company', 'Unknown')
                    chart_timeframe = structured_rec.get('timeframe', '1d')
            
            # 4. Hybrid Signal Decision
            final_signal = self._ensemble_decision(df, price_change_pct, structured_rec)
            
            # 5. Risk Management & User Personalization
            if final_signal['action'] != 'Hold':
                final_signal = self._apply_risk_management(final_signal, current_price)
            
            # 6. Personalize rationale based on user_type
            final_signal = self._personalize_output(final_signal, user_type)
            
            return {
                "symbol": detected_symbol,
                "company": company_name,
                "timeframe": chart_timeframe,
                "signal": final_signal,
                "analysis": ai_analysis,
                "predicted_price": predicted_price,
                "indicators": {
                    "rsi": df['RSI_14'].iloc[-1] if 'RSI_14' in df.columns else None,
                    "macd": df['MACD_12_26_9'].iloc[-1] if 'MACD_12_26_9' in df.columns else None
                }
            }
        except Exception as e:
            self.logger.error(f"Error generating signal: {e}")
            return None

    def _personalize_output(self, signal, user_type):
        """Tailors the rationale based on whether user owns the stock or not."""
        action = signal['action']
        original_rationale = signal.get('rationale', '')
        
        if user_type == "existing": # Sudah punya saham
            if action == "Buy":
                prefix = "💡 SARAN: Tambah Muatan (Average Up). "
            elif action == "Sell":
                prefix = "⚠️ SARAN: Amankan Profit / Cut Loss. "
            else:
                prefix = "⚖️ SARAN: Terus Pantau (Hold). "
        else: # Belum punya saham
            if action == "Buy":
                prefix = "✅ SARAN: Layak Dibeli (Entry). "
            elif action == "Sell":
                prefix = "❌ SARAN: Hindari Dulu (Wait & See). "
            else:
                prefix = "⏳ SARAN: Tunggu Momentum (Wait & See). "
        
        signal['rationale'] = prefix + original_rationale
        return signal

    def _ensemble_decision(self, df, price_change_pct, structured_rec):
        """Combines multiple model outputs and indicators into a final decision."""
        # 1. Indicator-based logic
        rsi = df['RSI_14'].iloc[-1] if 'RSI_14' in df.columns else 50
        macd = df['MACD_12_26_9'].iloc[-1] if 'MACD_12_26_9' in df.columns else 0
        macd_signal = df['MACDs_12_26_9'].iloc[-1] if 'MACDs_12_26_9' in df.columns else 0
        
        # Simple indicator signal
        indicator_signal = "Hold"
        if rsi < 30 or (macd > macd_signal and macd < 0):
            indicator_signal = "Buy"
        elif rsi > 70 or (macd < macd_signal and macd > 0):
            indicator_signal = "Sell"
            
        # 2. LSTM signal
        lstm_signal = "Buy" if price_change_pct > 0.015 else ("Sell" if price_change_pct < -0.015 else "Hold")
        
        # 3. Ollama signal
        ollama_signal = structured_rec.get('action', 'Hold') if structured_rec else "Hold"
        ollama_confidence = structured_rec.get('confidence', 0.5) if structured_rec else 0.5
        
        # 4. Final Weighted Decision
        signals = [indicator_signal, lstm_signal, ollama_signal]
        # Weighting: Indicators (40%), LSTM (30%), Ollama (30%)
        # For simplicity, if 2 out of 3 agree, use that. If all disagree, use indicator.
        buy_votes = signals.count("Buy")
        sell_votes = signals.count("Sell")
        
        if buy_votes >= 2:
            action = "Buy"
            confidence = 0.8
        elif sell_votes >= 2:
            action = "Sell"
            confidence = 0.8
        else:
            action = indicator_signal
            confidence = 0.6

        return {
            "action": action,
            "confidence": confidence,
            "rationale": f"Indicators ({indicator_signal}), LSTM ({lstm_signal}), AI ({ollama_signal}). RSI: {rsi:.1f}"
        }

    def _apply_risk_management(self, signal, current_price):
        """Calculates stop loss and take profit levels."""
        sl_pct = self.config['trading']['stop_loss_pct']
        tp_pct = self.config['trading']['take_profit_pct']
        
        if signal['action'] == "Buy":
            signal['entry_price'] = current_price
            signal['stop_loss'] = current_price * (1 - sl_pct)
            signal['take_profit'] = current_price * (1 + tp_pct)
        elif signal['action'] == "Sell":
            signal['entry_price'] = current_price
            signal['stop_loss'] = current_price * (1 + sl_pct)
            signal['take_profit'] = current_price * (1 - tp_pct)
            
        return signal

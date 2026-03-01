import numpy as np
import logging

class SignalGenerator:
    def __init__(self, config, image_processor, ts_analyzer, ollama_client):
        self.config = config
        self.image_processor = image_processor
        self.ts_analyzer = ts_analyzer
        self.ollama_client = ollama_client
        self.logger = logging.getLogger(__name__)

    def generate_signal(self, image_path, price_history):
        """Generates a trading signal by combining CNN, LSTM, and Ollama analysis."""
        try:
            # 1. CNN Feature Extraction
            cnn_features = self.image_processor.detect_patterns(image_path)
            
            # 2. LSTM Price Prediction
            predicted_price = self.ts_analyzer.predict_next_price(price_history)
            current_price = price_history[-1]
            price_change_pct = (predicted_price - current_price) / current_price
            
            # 3. Ollama Natural Language Analysis
            ollama_analysis = self.ollama_client.analyze_chart(image_path)
            structured_rec = self.ollama_client.get_structured_recommendation(ollama_analysis)
            
            # 4. Hybrid Signal Decision
            final_signal = self._ensemble_decision(price_change_pct, structured_rec)
            
            # 5. Risk Management
            if final_signal['action'] != 'Hold':
                final_signal = self._apply_risk_management(final_signal, current_price)
            
            return {
                "signal": final_signal,
                "analysis": ollama_analysis,
                "predicted_price": predicted_price
            }
        except Exception as e:
            self.logger.error(f"Error generating signal: {e}")
            return None

    def _ensemble_decision(self, price_change_pct, structured_rec):
        """Combines multiple model outputs into a final decision."""
        # Simple weighted ensemble logic
        lstm_signal = "Buy" if price_change_pct > 0.01 else ("Sell" if price_change_pct < -0.01 else "Hold")
        ollama_signal = structured_rec.get('action', 'Hold') if structured_rec else "Hold"
        confidence = structured_rec.get('confidence', 0.5) if structured_rec else 0.5
        
        # Priority logic: If both agree, high confidence
        if lstm_signal == ollama_signal:
            action = lstm_signal
            total_confidence = min(1.0, confidence + 0.2)
        else:
            # If they disagree, follow the one with higher weight (Ollama/Vision for patterns)
            action = ollama_signal
            total_confidence = confidence * 0.8
            
        return {
            "action": action,
            "confidence": total_confidence,
            "rationale": structured_rec.get('rationale', 'Mixed signals') if structured_rec else 'Based on price trend'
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

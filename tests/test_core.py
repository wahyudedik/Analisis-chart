import pytest
import yaml
import numpy as np
import torch
from core.image_processor import ImageProcessor
from core.time_series_model import TimeSeriesAnalyzer
from core.ollama_client import OllamaClient
from core.signal_generator import SignalGenerator

@pytest.fixture
def config():
    return {
        'trading': {
            'stop_loss_pct': 0.02,
            'take_profit_pct': 0.04,
            'symbol': 'TEST'
        },
        'models': {
            'input_shape': [224, 224],
            'lstm_hidden_size': 64,
            'lstm_layers': 1
        },
        'ollama': {
            'host': 'http://localhost:11434',
            'model': 'llama3-vision'
        }
    }

def test_image_processor_init(config):
    processor = ImageProcessor(config)
    assert processor.model is not None
    assert processor.device is not None

def test_ts_analyzer_prediction(config):
    analyzer = TimeSeriesAnalyzer(config)
    sequence = np.random.randn(30).astype(np.float32)
    prediction = analyzer.predict_next_price(sequence)
    assert isinstance(prediction, float)

def test_signal_generator_ensemble_decision(config):
    # Mock components
    processor = None
    analyzer = None
    ollama = None
    
    generator = SignalGenerator(config, processor, analyzer, ollama)
    
    # Test Buy signal ensemble
    rec = {'action': 'Buy', 'confidence': 0.8, 'rationale': 'Strong uptrend'}
    decision = generator._ensemble_decision(0.05, rec)
    assert decision['action'] == 'Buy'
    assert decision['confidence'] > 0.8

    # Test Hold signal ensemble
    rec = {'action': 'Hold', 'confidence': 0.5, 'rationale': 'Sideways'}
    decision = generator._ensemble_decision(0.0, rec)
    assert decision['action'] == 'Hold'

def test_risk_management_buy(config):
    generator = SignalGenerator(config, None, None, None)
    signal = {'action': 'Buy', 'confidence': 0.9}
    current_price = 100.0
    
    risk_signal = generator._apply_risk_management(signal, current_price)
    assert risk_signal['entry_price'] == 100.0
    assert risk_signal['stop_loss'] == 98.0
    assert risk_signal['take_profit'] == 104.0

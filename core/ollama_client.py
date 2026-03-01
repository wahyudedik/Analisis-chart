import requests
import json
import logging
import base64
from PIL import Image
import io

class OllamaClient:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.host = self.config['ollama']['host']
        self.model = self.config['ollama']['model']

    def _encode_image(self, image_path):
        """Encodes an image to base64 for transmission to Ollama."""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            self.logger.error(f"Error encoding image: {e}")
            return None

    def analyze_chart(self, image_path):
        """Analyzes a chart image using Ollama's vision capabilities."""
        image_base64 = self._encode_image(image_path)
        if not image_base64:
            return None
        
        prompt = (
            "Analyze this trading chart. Identify candlestick patterns, support and resistance levels, "
            "and technical indicator signals (MA, MACD, RSI, etc.). Provide a brief market sentiment "
            "and recommendation (Buy, Sell, or Hold)."
        )
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "images": [image_base64]
        }
        
        try:
            response = requests.post(f"{self.host}/api/generate", json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            analysis = result.get('response', 'No analysis received.')
            self.logger.info("Ollama chart analysis successful")
            return analysis
        except Exception as e:
            self.logger.error(f"Ollama connection error: {e}")
            return f"Ollama analysis error: {str(e)}"

    def get_structured_recommendation(self, analysis_text):
        """Extracts a structured recommendation from the analysis text."""
        prompt = (
            f"Based on the following analysis: '{analysis_text}', "
            "provide a structured recommendation in JSON format with fields: "
            "'action' (Buy/Sell/Hold), 'confidence' (0-1), 'entry_price', 'stop_loss', 'take_profit', 'rationale'."
        )
        
        payload = {
            "model": "llama3", # Assuming a standard LLM for extraction
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }
        
        try:
            response = requests.post(f"{self.host}/api/generate", json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            recommendation = json.loads(result.get('response', '{}'))
            self.logger.info("Ollama structured recommendation successful")
            return recommendation
        except Exception as e:
            self.logger.error(f"Error getting structured recommendation: {e}")
            return None

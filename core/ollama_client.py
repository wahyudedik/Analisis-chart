import logging
import base64
from PIL import Image
import io
import ollama

class OllamaClient:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.host = self.config['ollama']['host']
        self.model = self.config['ollama']['model']
        # Use the official ollama client
        self.client = ollama.Client(host=self.host)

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
        
        # Simpler prompt for local vision models like llava to avoid garbage output
        prompt = (
            "Analyze this stock chart. Look at the top-left for ticker/company. \n"
            "Identify price trend (Up/Down/Side), RSI, MACD, and patterns. \n"
            "Give a professional recommendation: Buy, Sell, or Hold."
        )
        
        try:
            # Check if model exists first
            model_list = self.client.list()
            models = [m.model for m in model_list.models]
            
            # Use user preferred model from config
            current_model = self.model
            if current_model not in models and f"{current_model}:latest" not in models:
                fallback_model = models[0] if models else "llama3:latest"
                self.logger.warning(f"Model {current_model} not found. Falling back to {fallback_model}.")
                current_model = fallback_model

            # Use official client
            response = self.client.generate(
                model=current_model,
                prompt=prompt,
                images=[image_base64] if "vision" in current_model.lower() or "llava" in current_model.lower() else None, 
                stream=False,
                options={"seed": 42, "temperature": 0} 
            )
            analysis = response.get('response', 'No analysis received.').strip()
            
            # Clean non-printable characters and handle potential garbage output
            import re
            analysis = re.sub(r'[^\x20-\x7E\n\r]', '', analysis)
            if "<unk>" in analysis or len(analysis) < 10:
                self.logger.error(f"Local model {current_model} produced garbage output. Analysis failed.")
                return "Error: Local vision model (Llava) failed to analyze the image clearly. Please try Gemini AI or check model installation."
                
            self.logger.info("Ollama chart analysis successful")
            return analysis
        except Exception as e:
            self.logger.error(f"Ollama connection error: {e}")
            return f"Ollama analysis error: {str(e)}"

    def get_structured_recommendation(self, analysis_text):
        """Extracts a structured recommendation from the analysis text."""
        prompt = (
            f"From the following technical analysis: '{analysis_text}', "
            "extract the key data in STRICT JSON format. \n"
            "JSON structure: \n"
            "{ \n"
            "  \"symbol\": \"4-letter Ticker (e.g. ARII)\", \n"
            "  \"company\": \"Full Company Name\", \n"
            "  \"timeframe\": \"Detected timeframe (e.g. 5m, 1d)\", \n"
            "  \"action\": \"Buy/Sell/Hold\", \n"
            "  \"confidence\": 0.0-1.0, \n"
            "  \"rationale\": \"Short summary of the reasoning\" \n"
            "} \n"
            "If a field is unknown, use \"Unknown\". Only return the JSON block."
        )
        
        try:
            response = self.client.generate(
                model="llama3:latest", 
                prompt=prompt,
                stream=False,
                format="json",
                options={"seed": 42, "temperature": 0} 
            )
            import json
            raw_response = response.get('response', '{}').strip()
            recommendation = json.loads(raw_response)
            self.logger.info(f"Ollama structured recommendation successful for {recommendation.get('symbol')}")
            return recommendation
        except Exception as e:
            self.logger.error(f"Error getting structured recommendation: {e}")
            # Fallback structure
            return {
                "symbol": "Unknown",
                "company": "Unknown",
                "timeframe": "Unknown",
                "action": "Hold",
                "confidence": 0.5,
                "rationale": "Extraction failed"
            }

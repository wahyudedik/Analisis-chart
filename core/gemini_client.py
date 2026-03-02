import google.generativeai as genai
import logging
from PIL import Image
import json
import re

class GeminiClient:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.api_key = self.config['gemini']['api_key']
        self.model_name = self.config['gemini']['model']
        
        genai.configure(api_key=self.api_key)
        # Attempt to list models to verify connection and find available models
        try:
            available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
            self.logger.info(f"Available Gemini models: {available_models}")
            
            # Check if preferred model is in the list (SDK often uses 'models/model-name' format)
            pref_model_full = f"models/{self.model_name}"
            if pref_model_full in available_models:
                self.model = genai.GenerativeModel(self.model_name)
            elif available_models:
                # Fallback to the first available model that supports generation
                fallback = available_models[0].replace("models/", "")
                self.logger.warning(f"Preferred model {self.model_name} not found. Using fallback: {fallback}")
                self.model = genai.GenerativeModel(fallback)
            else:
                self.model = genai.GenerativeModel(self.model_name)
        except Exception as e:
            self.logger.error(f"Error listing Gemini models: {e}")
            self.model = genai.GenerativeModel(self.model_name)

    def analyze_chart(self, image_path):
        """Analyzes a chart image using Gemini Vision API."""
        try:
            img = Image.open(image_path)
            
            prompt = (
                "Anda adalah Chief Technical Strategist di firma sekuritas ternama Indonesia. \n"
                "Analisis gambar chart ini dengan sangat detail dan profesional. \n"
                "Berikan output dalam Bahasa Indonesia dengan struktur berikut:\n\n"
                "1. **RINGKASAN EKSEKUTIF**: Pandangan umum pasar (Bullish/Bearish/Sideways) dan tingkat urgensi.\n"
                "2. **ANALISIS TEKNIKAL MENDALAM**:\n"
                "   - **Struktur Harga**: Support/Resistance terdekat dan pola chart (misal: Head & Shoulders, Flag, dll).\n"
                "   - **Analisis Volume**: Apakah pergerakan harga didukung oleh volume yang kuat?\n"
                "   - **Psikologi Candlestick**: Apa yang dikatakan oleh batang candlestick terakhir tentang pertarungan Buyer vs Seller?\n"
                "3. **INDIKATOR UTAMA**: Interpretasi tajam terhadap RSI, MACD, dan Moving Averages.\n"
                "4. **RENCANA AKSI (ACTION PLAN)**:\n"
                "   - Strategi: (Buy on Weakness / Buy on Breakout / Sell on Strength / Hold).\n"
                "   - Target Profit (TP) & Stop Loss (SL) yang logis berdasarkan chart.\n"
                "   - Risk/Reward Ratio: Apakah sepadan?\n\n"
                "Gunakan nada bicara yang otoritatif, objektif, dan sangat profesional."
            )
            
            response = self.model.generate_content([prompt, img])
            analysis = response.text
            
            # Clean non-printable characters
            import re
            analysis = re.sub(r'[^\x20-\x7E\n\r]', '', analysis)
            self.logger.info("Gemini chart analysis successful")
            return analysis
        except Exception as e:
            self.logger.error(f"Gemini analysis error: {e}")
            return f"Gemini analysis error: {str(e)}"

    def get_structured_recommendation(self, analysis_text):
        """Extracts a structured recommendation from the analysis text using Gemini."""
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
            "  \"rationale\": \"Short summary of the reasoning in Indonesian\" \n"
            "} \n"
            "If a field is unknown, use \"Unknown\". Only return the JSON block."
        )
        
        try:
            response = self.model.generate_content(prompt)
            raw_response = response.text.strip()
            
            # Extract JSON from potential markdown code blocks
            json_match = re.search(r'\{.*\}', raw_response, re.DOTALL)
            if json_match:
                raw_response = json_match.group(0)
                
            recommendation = json.loads(raw_response)
            self.logger.info(f"Gemini structured recommendation successful for {recommendation.get('symbol')}")
            return recommendation
        except Exception as e:
            self.logger.error(f"Error getting structured recommendation from Gemini: {e}")
            return {
                "symbol": "Unknown",
                "company": "Unknown",
                "timeframe": "Unknown",
                "action": "Hold",
                "confidence": 0.5,
                "rationale": "Extraction failed"
            }

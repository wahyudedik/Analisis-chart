import pandas as pd
import os
from datetime import datetime
import json
import zipfile
import logging
import shutil

class MLDataManager:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.data_path = "data/ml_training_data.csv"
        self.img_training_dir = "data/ml_images"
        self.processed_data_dir = "data/processed"
        self._init_storage()

    def _init_storage(self):
        """Initializes the CSV storage and directories if they don't exist."""
        if not os.path.exists(self.data_path):
            df = pd.DataFrame(columns=[
                'timestamp', 'symbol', 'company', 'action', 'confidence', 
                'rsi', 'macd', 'user_feedback', 'is_correct', 'image_path', 'processed_data_path'
            ])
            df.to_csv(self.data_path, index=False)
        
        if not os.path.exists(self.img_training_dir):
            os.makedirs(self.img_training_dir)
            
        if not os.path.exists(self.processed_data_dir):
            os.makedirs(self.processed_data_dir)

    def save_prediction(self, result, image_path=None, processed_df=None, user_feedback=None, is_correct=None):
        """Saves a prediction result, its image, and processed technical data."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            symbol = result.get('symbol', 'UNK')
            
            # 1. Save Raw Image
            saved_img_path = None
            if image_path and os.path.exists(image_path):
                ext = os.path.splitext(image_path)[1]
                img_filename = f"{timestamp}_{symbol}{ext}"
                saved_img_path = os.path.join(self.img_training_dir, img_filename)
                shutil.copy(image_path, saved_img_path)
                self.logger.info(f"Image saved for ML: {saved_img_path}")

            # 2. Save Processed Technical Data (CSV Snapshot)
            saved_processed_path = None
            if processed_df is not None and not processed_df.empty:
                processed_filename = f"{timestamp}_{symbol}_data.csv"
                saved_processed_path = os.path.join(self.processed_data_dir, processed_filename)
                processed_df.to_csv(saved_processed_path)
                self.logger.info(f"Processed data saved for ML: {saved_processed_path}")

            new_data = {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'symbol': symbol,
                'company': result.get('company'),
                'action': result.get('signal', {}).get('action'),
                'confidence': result.get('signal', {}).get('confidence'),
                'rsi': result.get('indicators', {}).get('rsi'),
                'macd': result.get('indicators', {}).get('macd'),
                'user_feedback': user_feedback,
                'is_correct': is_correct,
                'image_path': saved_img_path,
                'processed_data_path': saved_processed_path
            }
            
            df = pd.read_csv(self.data_path)
            # Check if we are updating an existing entry (feedback loop)
            # For simplicity, we just append new feedback rows or new predictions
            df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
            df.to_csv(self.data_path, index=False)
            return True
        except Exception as e:
            self.logger.error(f"Error saving ML data: {e}")
            return False

    def get_performance_metrics(self):
        """Calculates model performance based on user feedback."""
        if not os.path.exists(self.data_path):
            return None
        df = pd.read_csv(self.data_path)
        if df.empty or df['is_correct'].isnull().all():
            return None
        
        total_feedback = df['is_correct'].count()
        correct_preds = df[df['is_correct'] == True].shape[0]
        accuracy = (correct_preds / total_feedback) * 100 if total_feedback > 0 else 0
        
        return {
            'accuracy': accuracy,
            'total_samples': total_feedback,
            'recent_trades': df.tail(10)
        }

    def run_annual_backup(self):
        """Compresses and archives data annually."""
        year = datetime.now().year
        backup_name = f"backups/ml_data_backup_{year}.zip"
        os.makedirs("backups", exist_ok=True)
        
        try:
            with zipfile.ZipFile(backup_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
                zipf.write(self.data_path, arcname=os.path.basename(self.data_path))
            self.logger.info(f"Annual backup created: {backup_name}")
            return backup_name
        except Exception as e:
            self.logger.error(f"Backup failed: {e}")
            return None

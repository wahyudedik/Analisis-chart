import cv2
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
import numpy as np
import logging

class ImageProcessor:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()
        self.transform = self._get_transforms()

    def _load_model(self):
        """Loads a pre-trained ResNet50 model for feature extraction."""
        try:
            weights = ResNet50_Weights.DEFAULT
            model = resnet50(weights=weights)
            # Remove the last classification layer to use as feature extractor
            self.feature_extractor = torch.nn.Sequential(*(list(model.children())[:-1]))
            self.feature_extractor.to(self.device)
            self.feature_extractor.eval()
            self.logger.info(f"Loaded ResNet50 model on {self.device}")
            return self.feature_extractor
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise

    def _get_transforms(self):
        """Returns the image transformation pipeline."""
        return transforms.Compose([
            transforms.Resize(tuple(self.config['models']['input_shape'])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def preprocess_image(self, image_path):
        """Preprocesses the image for the model."""
        try:
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image).unsqueeze(0)
            return input_tensor.to(self.device)
        except Exception as e:
            self.logger.error(f"Error preprocessing image {image_path}: {e}")
            return None

    def extract_features(self, image_path):
        """Extracts features from the image using CNN."""
        input_tensor = self.preprocess_image(image_path)
        if input_tensor is None:
            return None
        
        with torch.no_grad():
            features = self.model(input_tensor)
            # Flatten the features
            features = features.view(features.size(0), -1)
            return features.cpu().numpy()

    def detect_patterns(self, image_path):
        """
        Placeholder for specific pattern detection logic (candlestick, support/resistance).
        In a real scenario, this might involve a custom-trained object detection model (YOLO/Faster R-CNN).
        """
        # For now, return features as a proxy for pattern recognition
        features = self.extract_features(image_path)
        self.logger.info(f"Features extracted from {image_path}")
        return features

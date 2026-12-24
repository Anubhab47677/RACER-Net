"""Combine the two encoders without changing the trained preprocessing."""
from .image_encoder import ImageEncoder
from .text_encoder import TextEncoder


class FeatureExtractor:
    def __init__(self, device='cpu'):
        self.image_encoder = ImageEncoder(device=device)
        self.text_encoder = TextEncoder(device=device)

    def extract(self, image, text):
        """Return (image_features, text_features), before scaling."""
        return self.image_encoder.encode(image), self.text_encoder.encode(text)

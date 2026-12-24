"""Frozen ResNet50 feature encoder matching the Colab training pipeline."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMAGE_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
IMAGE_DIM = 2048
DEFAULT_WEIGHTS_PATH = (PROJECT_ROOT / 'models/encoders/resnet50'
                        / IMAGE_WEIGHTS.url.rsplit('/', 1)[-1])


class ImageEncoder:
    def __init__(self, weights_path=DEFAULT_WEIGHTS_PATH, device='cpu'):
        self.device = torch.device(device)
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f'{path} missing. Run python -m scripts.download_encoders')
        model = resnet50(weights=None)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        model.fc = nn.Identity()
        self.model = model.requires_grad_(False).to(self.device).eval()
        self.transform = IMAGE_WEIGHTS.transforms()

    @torch.inference_mode()
    def encode(self, image: Image.Image) -> np.ndarray:
        """Return raw, unscaled float32 features of shape (1, 2048)."""
        if not isinstance(image, Image.Image):
            raise TypeError('Expected a PIL image')
        batch = self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)
        result = self.model(batch).cpu().float().numpy()
        if result.shape != (1, IMAGE_DIM) or not np.isfinite(result).all():
            raise ValueError('Invalid ResNet50 embedding')
        return result

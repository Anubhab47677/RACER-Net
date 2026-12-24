"""Frozen DistilBERT with the notebook's attention-mask-aware mean pooling."""
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEXT_MODEL_NAME = 'distilbert/distilbert-base-uncased'
TEXT_DIM = 768
MAX_LENGTH = 128
DEFAULT_MODEL_DIR = PROJECT_ROOT / 'models/encoders/distilbert'


def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class TextEncoder:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device='cpu'):
        from transformers import AutoModel, AutoTokenizer
        self.device = torch.device(device)
        model_dir = Path(model_dir)
        if not (model_dir / 'config.json').is_file():
            raise FileNotFoundError(f'{model_dir} missing model. Run python -m scripts.download_encoders')
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        if self.model.config.model_type != 'distilbert' or self.model.config.hidden_size != TEXT_DIM:
            raise ValueError('Unexpected text encoder architecture')
        self.model = self.model.requires_grad_(False).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, text: str) -> np.ndarray:
        """Return raw, unscaled float32 features of shape (1, 768)."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError('A nonempty caption is required')
        inputs = self.tokenizer([text], padding=True, truncation=True,
                                max_length=MAX_LENGTH, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        hidden = self.model(**inputs).last_hidden_state
        result = masked_mean_pool(hidden, inputs['attention_mask']).cpu().float().numpy()
        if result.shape != (1, TEXT_DIM) or not np.isfinite(result).all():
            raise ValueError('Invalid DistilBERT embedding')
        return result

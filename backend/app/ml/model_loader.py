"""Strictly restore the frozen classifier and training-fitted feature scalers."""
from dataclasses import dataclass
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import torch
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .racer_net import RACERNet
from .baseline import AdaptiveFusionNet

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = PROJECT_ROOT / 'models'
MODEL_SEEDS = {'racer_full': (42, 123, 2026), 'equal': (42,)}


@dataclass(frozen=True)
class ModelArtifacts:
    model: torch.nn.Module
    image_scaler: StandardScaler
    text_scaler: StandardScaler
    fake_label: int
    real_label: int
    model_name: str
    seed: int
    device: torch.device


def _load_scaler(path, dimension):
    # Joblib uses pickle. Only load your own trusted training exports.
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        scaler = joblib.load(path)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f'Expected StandardScaler: {path}')
    check_is_fitted(scaler)
    if scaler.n_features_in_ != dimension:
        raise ValueError(f'Unexpected feature count in {path}: {scaler.n_features_in_}')
    if not np.isfinite(scaler.transform(np.zeros((1, dimension), dtype=np.float32))).all():
        raise ValueError(f'Invalid scaler: {path}')
    return scaler


def load_artifacts(model_name='racer_full', seed=42, device='cpu', model_dir=DEFAULT_MODEL_DIR):
    if model_name not in MODEL_SEEDS or seed not in MODEL_SEEDS[model_name]:
        raise ValueError(f'Unsupported model/seed combination: {model_name}/{seed}')
    model_dir = Path(model_dir)
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    path = model_dir / 'checkpoints' / f'{model_name}_seed_{seed}.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['seed'] != seed:
        raise ValueError(f'Checkpoint seed mismatch: {path}')
    kwargs = {'hidden_dim': checkpoint['hidden_dim'], 'dropout': checkpoint['dropout']}
    if model_name == 'racer_full':
        config = checkpoint['config']
        if checkpoint['experiment'] != model_name or config['adaptive'] is not True or config['interaction'] is not True:
            raise ValueError('Expected full RACER-Net checkpoint')
        model = RACERNet(**kwargs, adaptive=config['adaptive'], interaction=config['interaction'])
    else:
        if checkpoint['mode'] != 'equal':
            raise ValueError('Expected equal-weight fusion checkpoint')
        model = AdaptiveFusionNet(**kwargs, mode='equal')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError(f'Nonfinite checkpoint parameters: {path}')
    model = model.requires_grad_(False).to(device).eval()
    image_scaler = _load_scaler(model_dir / 'scalers/fusion_image_scaler.joblib', 2048)
    text_scaler = _load_scaler(model_dir / 'scalers/fusion_text_scaler.joblib', 768)
    mapping = json.loads((model_dir / 'calibration/label_mapping.json').read_text(encoding='utf-8-sig'))
    fake, real = mapping['primary_fake_label'], mapping['primary_real_label']
    if type(fake) is not int or type(real) is not int or (fake, real) != (0, 1):
        raise ValueError('Label mapping does not match this notebook (0=fake, 1=true)')
    return ModelArtifacts(model, image_scaler, text_scaler, fake, real, model_name, seed, device)

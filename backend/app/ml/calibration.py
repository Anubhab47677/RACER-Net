"""Validation-fitted temperature scaling and selective prediction (Phase 6)."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[3] / 'models/calibration/calibration_parameters.json'
_MODEL_KEYS = {'racer_full': 'racer_full', 'equal': 'B4D_Equal_Fusion'}


@dataclass(frozen=True)
class CalibrationParameters:
    temperature: float
    confidence_threshold: float
    target_validation_coverage: float

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Temperature must be finite and positive')
        if not math.isfinite(self.confidence_threshold) or not .5 <= self.confidence_threshold <= 1:
            raise ValueError('Invalid confidence threshold')
        if not math.isfinite(self.target_validation_coverage) or not 0 < self.target_validation_coverage <= 1:
            raise ValueError('Invalid validation coverage target')


def load_calibration(model_name, seed, path=DEFAULT_CALIBRATION_PATH):
    if model_name not in _MODEL_KEYS:
        raise ValueError(f'Unsupported model: {model_name}')
    key = f'{_MODEL_KEYS[model_name]}_{seed}'
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if key not in data:
        raise ValueError(f'Missing calibration for {key}')
    entry = data[key]
    keys = ('temperature', 'confidence_threshold', 'target_validation_coverage')
    if any(type(entry.get(k)) not in (int, float) for k in keys):
        raise ValueError(f'Invalid calibration entry for {key}')
    return CalibrationParameters(*(float(entry[k]) for k in keys))


def apply_temperature(probabilities, temperature):
    """Same clipped log-probability scaling as the research notebook."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] == 0 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Expected valid (N, 2) probabilities')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    logp = np.log(np.clip(p, 1e-12, 1.0))
    # Subtract maximum before division for numerical stability.
    with np.errstate(over='ignore', under='ignore'):
        scaled = (logp - logp.max(axis=1, keepdims=True)) / temperature
        exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)

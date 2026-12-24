"""Frozen prediction pipeline with optional validation calibration and occlusion."""
import numpy as np
import torch
from PIL import Image

from .model_loader import load_artifacts
from .preprocessing import FeatureExtractor
from .calibration import DEFAULT_CALIBRATION_PATH, load_calibration, apply_temperature
from .explainability import modality_attribution

DISCLAIMER = ('Research model screening signal, not a verified factual judgment. '
              'Probabilities are uncalibrated. Reliability scores estimate feature quality, not factual truth.')


def _scaled_tensor(features, scaler, dimension, device):
    features = np.asarray(features, dtype=np.float32)
    if features.shape != (1, dimension) or not np.isfinite(features).all():
        raise ValueError(f'Expected finite raw features of shape (1, {dimension})')
    scaled = scaler.transform(features).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError('Nonfinite standardized features')
    return torch.from_numpy(scaled).to(device)


class PredictionPipeline:
    def __init__(self, model_name='racer_full', seed=42, device='cpu', *, artifacts=None, extractor=None, calibrate=False, explain=False,
                 calibration_path=DEFAULT_CALIBRATION_PATH):
        self.artifacts = artifacts if artifacts is not None else load_artifacts(model_name, seed, device)
        self.calibration = (load_calibration(self.artifacts.model_name, self.artifacts.seed, calibration_path)
                            if calibrate else None)
        self.explain = explain
        self.extractor = extractor if extractor is not None else FeatureExtractor(device=str(self.artifacts.device))

    @torch.inference_mode()
    def predict_features(self, image_features, text_features):
        """Predict from raw unscaled embeddings (single paired sample)."""
        a = self.artifacts
        visual = _scaled_tensor(image_features, a.image_scaler, 2048, a.device)
        textual = _scaled_tensor(text_features, a.text_scaler, 768, a.device)
        outputs = a.model(visual, textual)
        logits, weights = outputs[:2]
        reliability = outputs[2] if len(outputs) == 3 else None
        if logits.shape != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError('Invalid model logits')
        if weights.shape != (1, 2) or not torch.isfinite(weights).all() or not torch.allclose(weights.sum(1), torch.ones(1, device=a.device), atol=1e-6) or not ((weights >= 0) & (weights <= 1)).all():
            raise ValueError('Invalid fusion weights')
        if reliability is not None and (reliability.shape != (1, 2) or not torch.isfinite(reliability).all() or not ((reliability >= 0) & (reliability <= 1)).all()):
            raise ValueError('Invalid reliability scores')
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(logits.argmax(1).item())
        result = {
            'model': a.model_name,
            'seed': a.seed,
            'prediction': 'potentially_misleading' if pred == a.fake_label else 'likely_authentic',
            'raw_label': pred,
            'probabilities': {'authentic': float(probs[a.real_label]), 'misleading': float(probs[a.fake_label])},
            'confidence': float(probs.max()),
            'calibrated': False,
            'logits': {'authentic': float(logits[0, a.real_label]), 'misleading': float(logits[0, a.fake_label])},
            'fusion_weights': {'image': float(weights[0, 0]), 'text': float(weights[0, 1])},
            'modality_reliability': None if reliability is None else {'image': float(reliability[0, 0]), 'text': float(reliability[0, 1])},
            'disclaimer': DISCLAIMER,
        }

        if self.calibration is not None:
            params = self.calibration
            adjusted = apply_temperature(probs.cpu().numpy()[None, :], params.temperature)[0]
            confidence = float(adjusted[pred])
            accepted = confidence >= params.confidence_threshold
            result.update({
                'raw_probabilities': result['probabilities'].copy(),
                'raw_confidence': result['confidence'],
                'probabilities': {'authentic': float(adjusted[a.real_label]),
                                  'misleading': float(adjusted[a.fake_label])},
                'confidence': confidence,
                'calibrated': True,
                'model_prediction': result['prediction'],
                'prediction': result['prediction'] if accepted else 'uncertain',
                'accepted': accepted,
                'calibration': {'temperature': params.temperature,
                                'confidence_threshold': params.confidence_threshold,
                                'target_validation_coverage': params.target_validation_coverage},
                'disclaimer': ('Research model screening signal, not a verified factual judgment. '
                               'Calibration and rejection threshold were fitted on validation data; '
                               'coverage and accuracy may differ on new inputs. '
                               'Reliability scores estimate feature quality, not factual truth.'),
            })
        if self.explain:
            result['modality_attribution'] = modality_attribution(a.model, visual, textual, probs, pred)
        return result

    def predict(self, image, text):
        """Encode a PIL image and caption, then run the frozen classifier."""
        if not isinstance(image, Image.Image):
            raise TypeError('Expected a PIL image')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('A nonempty caption is required')
        visual, textual = self.extractor.extract(image, text.strip())
        return self.predict_features(visual, textual)

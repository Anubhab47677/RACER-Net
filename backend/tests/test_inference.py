"""Offline synthetic tests plus explicit end-to-end tests using exported artifacts."""
import json
import numpy as np
import pytest
import torch
import joblib
from PIL import Image
from sklearn.preprocessing import StandardScaler
from backend.app.ml.racer_net import RACERNet
from backend.app.ml.baseline import AdaptiveFusionNet
from backend.app.ml.model_loader import load_artifacts
from backend.app.ml.inference import PredictionPipeline


class StubExtractor:
    def extract(self, image, text):
        return np.zeros((1, 2048), np.float32), np.zeros((1, 768), np.float32)


@pytest.fixture
def synthetic_dir(tmp_path):
    for folder in ('checkpoints', 'scalers', 'calibration'):
        (tmp_path / folder).mkdir()
    for modality, dim in [('image', 2048), ('text', 768)]:
        scaler = StandardScaler().fit(np.stack([np.zeros(dim), np.ones(dim)]))
        joblib.dump(scaler, tmp_path / 'scalers' / f'fusion_{modality}_scaler.joblib')
    (tmp_path / 'calibration/label_mapping.json').write_text(json.dumps({'primary_fake_label': 0, 'primary_real_label': 1}))
    model = RACERNet()
    # Fixed logits [3, -1] prove that model class 0 maps to misleading.
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([3., -1.]))
    torch.save({'model_state_dict': model.state_dict(), 'experiment': 'racer_full',
                'config': {'adaptive': True, 'interaction': True}, 'seed': 42,
                'hidden_dim': 128, 'dropout': .4}, tmp_path / 'checkpoints/racer_full_seed_42.pt')
    equal = AdaptiveFusionNet(mode='equal')
    torch.save({'model_state_dict': equal.state_dict(), 'mode': 'equal', 'seed': 42,
                'hidden_dim': 128, 'dropout': .4}, tmp_path / 'checkpoints/equal_seed_42.pt')
    return tmp_path


def test_unit_racer_inference(synthetic_dir):
    a = load_artifacts(model_dir=synthetic_dir)
    assert not a.model.training and all(not p.requires_grad for p in a.model.parameters())
    pipeline = PredictionPipeline(artifacts=a, extractor=StubExtractor())
    result = pipeline.predict(Image.new('RGB', (224, 224)), 'A sample caption')
    assert result['raw_label'] == 0 and result['prediction'] == 'potentially_misleading'
    assert result['probabilities']['misleading'] == pytest.approx(1 / (1 + np.exp(-4)))
    assert result['calibrated'] is False
    assert sum(result['fusion_weights'].values()) == pytest.approx(1)
    assert result['modality_reliability'] == {'image': .5, 'text': .5}
    json.dumps(result, allow_nan=False)


def test_unit_equal_inference(synthetic_dir):
    a = load_artifacts('equal', model_dir=synthetic_dir)
    pipeline = PredictionPipeline(artifacts=a, extractor=StubExtractor())
    result = pipeline.predict(Image.new('RGB', (224, 224)), 'A sample caption')
    assert result['fusion_weights'] == {'image': .5, 'text': .5}
    assert result['modality_reliability'] is None
    assert sum(result['probabilities'].values()) == pytest.approx(1)


def test_unit_invalid_inputs(synthetic_dir):
    pipeline = PredictionPipeline(artifacts=load_artifacts(model_dir=synthetic_dir), extractor=StubExtractor())
    with pytest.raises(ValueError):
        pipeline.predict(Image.new('RGB', (224, 224)), '  ')
    with pytest.raises(TypeError):
        pipeline.predict('not an image', 'caption')
    with pytest.raises(ValueError):
        pipeline.predict_features(np.zeros((1, 10)), np.zeros((1, 768)))
    with pytest.raises(ValueError):
        pipeline.predict_features(np.full((1, 2048), np.nan), np.zeros((1, 768)))
    with pytest.raises(ValueError):
        load_artifacts('equal', 123, model_dir=synthetic_dir)


def test_unit_mapping_mismatch(synthetic_dir):
    (synthetic_dir / 'calibration/label_mapping.json').write_text(json.dumps({'primary_fake_label': 1, 'primary_real_label': 0}))
    with pytest.raises(ValueError, match='Label mapping'):
        load_artifacts(model_dir=synthetic_dir)


def test_real_end_to_end():
    # Synthetic picture is only a plumbing test; no ground truth is asserted.
    pipeline = PredictionPipeline()
    image = Image.new('RGB', (320, 240), (120, 90, 160))
    caption = 'An example image accompanies a news caption.'
    result = pipeline.predict(image, caption)
    again = pipeline.predict(image, caption)
    assert sum(result['probabilities'].values()) == pytest.approx(1)
    assert sum(result['fusion_weights'].values()) == pytest.approx(1)
    assert all(0 <= x <= 1 for x in result['modality_reliability'].values())
    assert result['confidence'] == pytest.approx(again['confidence'], abs=1e-6)
    json.dumps(result, allow_nan=False)

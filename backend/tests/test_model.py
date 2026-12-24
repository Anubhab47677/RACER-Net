"""Architecture and deployment checkpoint smoke tests."""
from pathlib import Path

import pytest
import torch

from backend.app.ml.racer_net import RACERNet
from backend.app.ml.baseline import AdaptiveFusionNet

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / 'models' / 'checkpoints'


def assert_outputs(model, is_racer):
    model.eval()
    g = torch.Generator().manual_seed(42)
    image = torch.randn(4, 2048, generator=g)
    text = torch.randn(4, 768, generator=g)
    with torch.inference_mode():
        outputs = model(image, text)
        repeated = model(image, text)
    logits, weights = outputs[:2]
    assert logits.shape == (4, 2)
    assert weights.shape == (4, 2)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(weights).all()
    assert ((weights >= 0) & (weights <= 1)).all()
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(4))
    torch.testing.assert_close(logits, repeated[0])
    if is_racer:
        reliability = outputs[2]
        assert reliability.shape == (4, 2)
        assert torch.isfinite(reliability).all()
        assert ((reliability >= 0) & (reliability <= 1)).all()
        torch.testing.assert_close(weights[:, 0], 0.5 + 0.5 * (reliability[:, 0] - reliability[:, 1]))
    else:
        torch.testing.assert_close(weights, torch.full((4, 2), 0.5))
    probabilities = torch.softmax(logits, dim=1)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(4))


def test_racer_architecture():
    assert_outputs(RACERNet(), True)


def test_equal_architecture():
    assert_outputs(AdaptiveFusionNet(mode='equal'), False)


@pytest.mark.parametrize('seed', [42, 123, 2026])
def test_racer_checkpoint(seed):
    path = CHECKPOINT_DIR / f'racer_full_seed_{seed}.pt'
    assert path.is_file(), f'Missing checkpoint: {path}'
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    assert ckpt['seed'] == seed
    assert ckpt['experiment'] == 'racer_full'
    config = ckpt['config']
    assert config['adaptive'] and config['interaction']
    model = RACERNet(hidden_dim=ckpt['hidden_dim'], dropout=ckpt['dropout'],
                     adaptive=config['adaptive'], interaction=config['interaction'])
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    assert_outputs(model, True)


def test_equal_checkpoint():
    path = CHECKPOINT_DIR / 'equal_seed_42.pt'
    assert path.is_file(), f'Missing checkpoint: {path}'
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    assert ckpt['mode'] == 'equal' and ckpt['seed'] == 42
    model = AdaptiveFusionNet(mode=ckpt['mode'], hidden_dim=ckpt['hidden_dim'], dropout=ckpt['dropout'])
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    assert_outputs(model, False)

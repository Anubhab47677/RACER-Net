"""Offline unit tests and real pretrained encoder smoke tests."""
import numpy as np
import pytest
import torch
from PIL import Image
from backend.app.ml.image_encoder import ImageEncoder, IMAGE_WEIGHTS, DEFAULT_WEIGHTS_PATH
from backend.app.ml.text_encoder import TextEncoder, masked_mean_pool, DEFAULT_MODEL_DIR


def test_unit_image_preprocessing():
    image = Image.new('L', (320, 240), 100)
    batch = IMAGE_WEIGHTS.transforms()(image.convert('RGB'))
    assert batch.shape == (3, 224, 224)
    assert torch.isfinite(batch).all()


def test_unit_masked_pooling():
    hidden = torch.tensor([[[1., 2.], [3., 4.], [100., 200.]],
                           [[6., 8.], [99., 99.], [99., 99.]]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    torch.testing.assert_close(masked_mean_pool(hidden, mask), torch.tensor([[2., 3.], [6., 8.]]))


def test_pretrained_image():
    assert DEFAULT_WEIGHTS_PATH.is_file(), 'Run python -m scripts.download_encoders first'
    encoder = ImageEncoder()
    image = Image.new('RGB', (320, 240), (125, 90, 170))
    out = encoder.encode(image)
    assert out.shape == (1, 2048) and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert not encoder.model.training
    assert all(not p.requires_grad for p in encoder.model.parameters())
    np.testing.assert_allclose(out, encoder.encode(image), rtol=1e-5, atol=1e-6)


def test_pretrained_text():
    assert (DEFAULT_MODEL_DIR / 'encoder_metadata.json').is_file(), 'Run python -m scripts.download_encoders first'
    encoder = TextEncoder()
    caption = 'A photo accompanies this news headline.'
    out = encoder.encode(caption)
    assert out.shape == (1, 768) and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert not encoder.model.training
    assert all(not p.requires_grad for p in encoder.model.parameters())
    np.testing.assert_allclose(out, encoder.encode(caption), rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        encoder.encode('   ')

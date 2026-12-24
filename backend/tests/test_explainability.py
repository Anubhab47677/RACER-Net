import pytest
import torch
from backend.app.ml.explainability import modality_attribution


class ToyModel(torch.nn.Module):
    def forward(self, visual, textual):
        score = 2 * visual[:, 0] - textual[:, 0]
        logits = torch.stack((score, torch.zeros_like(score)), dim=1)
        return logits, torch.full_like(logits, .5)


def test_signed_occlusion():
    model = ToyModel().eval()
    visual, textual = torch.ones(1, 2048), torch.ones(1, 768)
    probs = model(visual, textual)[0].softmax(1)[0]
    result = modality_attribution(model, visual, textual, probs, 0)
    assert result['image_effect'] > 0
    assert result['text_effect'] < 0
    assert result['image_effect'] == pytest.approx(float(probs[0] - torch.sigmoid(torch.tensor(-1.))))
    assert torch.all(visual == 1) and torch.all(textual == 1)


def test_training_mode_rejected():
    with pytest.raises(ValueError, match='evaluation mode'):
        modality_attribution(ToyModel(), torch.zeros(1, 2048), torch.zeros(1, 768), torch.tensor([.5,.5]), 0)

"""Raw-probability modality occlusion matching the Phase 6 notebook."""
import torch


@torch.inference_mode()
def modality_attribution(model, visual, textual, full_probabilities, raw_label):
    """Replace each standardized feature vector with zeros (training mean).

    Effects are signed differences in the original predicted class probability.
    This is sensitivity analysis, not causal or factual attribution.
    """
    if model.training:
        raise ValueError('Attribution requires evaluation mode')
    if visual.shape != (1, 2048) or textual.shape != (1, 768):
        raise ValueError('Expected one standardized image/text pair')
    if raw_label not in (0, 1) or full_probabilities.shape != (2,):
        raise ValueError('Invalid full prediction')
    full = float(full_probabilities[raw_label])
    def score(v, t):
        logits = model(v, t)[0]
        if logits.shape != (1, 2) or not torch.isfinite(logits).all():
            raise ValueError('Invalid occlusion logits')
        return float(torch.softmax(logits, dim=1)[0, raw_label])
    no_image = score(torch.zeros_like(visual), textual)
    no_text = score(visual, torch.zeros_like(textual))
    return {'method': 'standardized_mean_occlusion', 'probability_space': 'uncalibrated',
            'target_raw_label': raw_label, 'full_probability': full,
            'without_image_probability': no_image, 'without_text_probability': no_text,
            'image_effect': full - no_image, 'text_effect': full - no_text,
            'disclaimer': 'Signed changes in model score, not proof of factual truth or causal importance.'}

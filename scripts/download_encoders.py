"""Download and validate the original pretrained encoders; no training."""
import argparse
import json
from pathlib import Path
import hashlib
import torch
import torchvision
import transformers
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer

from backend.app.ml.image_encoder import (DEFAULT_WEIGHTS_PATH, IMAGE_WEIGHTS, ImageEncoder)
from backend.app.ml.text_encoder import (DEFAULT_MODEL_DIR, TEXT_MODEL_NAME, TextEncoder, MAX_LENGTH)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default=None, help='Original DistilBERT commit hash, if known')
    args = parser.parse_args()
    DEFAULT_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not DEFAULT_WEIGHTS_PATH.is_file():
        print('Downloading ResNet50 ImageNet V2 weights...', flush=True)
        torch.hub.load_state_dict_from_url(IMAGE_WEIGHTS.url,
            model_dir=str(DEFAULT_WEIGHTS_PATH.parent), map_location='cpu',
            progress=True, check_hash=True, weights_only=True)
    digest = sha256(DEFAULT_WEIGHTS_PATH)
    expected_prefix = DEFAULT_WEIGHTS_PATH.stem.rsplit('-', 1)[-1]
    if not digest.startswith(expected_prefix):
        raise RuntimeError(f'ResNet50 checksum mismatch: {DEFAULT_WEIGHTS_PATH}. Back up and remove this bad file before retrying.')
    ImageEncoder()  # Strictly validate the weights before proceeding.
    print('[VALID] ResNet50 weights', flush=True)

    metadata_path = DEFAULT_MODEL_DIR / 'encoder_metadata.json'
    if metadata_path.is_file():
        meta = json.loads(metadata_path.read_text(encoding='utf-8'))
        revision = meta['revision']
        if meta['model'] != TEXT_MODEL_NAME or (args.revision and args.revision != revision):
            raise ValueError('Existing DistilBERT metadata differs; back up the encoder folder before replacing it.')
    else:
        # Resolve one commit so model and tokenizer cannot come from different revisions.
        revision = HfApi().model_info(TEXT_MODEL_NAME, revision=args.revision).sha
        print(f'Downloading DistilBERT revision {revision}...', flush=True)
        tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME, revision=revision)
        model = AutoModel.from_pretrained(TEXT_MODEL_NAME, revision=revision)
        tokenizer.save_pretrained(str(DEFAULT_MODEL_DIR))
        model.save_pretrained(str(DEFAULT_MODEL_DIR), safe_serialization=True)
        del model, tokenizer
        TextEncoder()  # Check local loading before marking it complete.
        metadata_path.write_text(json.dumps({'model': TEXT_MODEL_NAME, 'revision': revision}, indent=2), encoding='utf-8')
    TextEncoder()
    print('[VALID] DistilBERT weights and tokenizer')
    report = {'image_model': 'resnet50', 'image_weights': IMAGE_WEIGHTS.name,
              'image_sha256': digest, 'text_model': TEXT_MODEL_NAME,
              'text_revision': revision, 'text_max_length': MAX_LENGTH,
              'text_pooling': 'masked_mean', 'torch': str(torch.__version__),
              'torchvision': torchvision.__version__, 'transformers': transformers.__version__}
    report_path = DEFAULT_MODEL_DIR.parent / 'encoder_versions.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('BOTH ENCODERS READY')


if __name__ == '__main__':
    main()

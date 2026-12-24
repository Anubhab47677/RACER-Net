"""Local end-to-end prediction from a user-supplied image and caption."""
import argparse
import json
from pathlib import Path
from PIL import Image
from backend.app.ml.inference import PredictionPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--text', required=True)
    parser.add_argument('--model', choices=['racer_full', 'equal'], default='racer_full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--raw', action='store_true', help='Disable calibration')
    parser.add_argument('--no-explain', action='store_true', help='Disable modality occlusion')
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f'Image not found: {args.image}')
    if not args.text.strip():
        parser.error('Caption cannot be empty')
    with Image.open(args.image) as source:
        image = source.convert('RGB')
    pipeline = PredictionPipeline(model_name=args.model, seed=args.seed, calibrate=not args.raw, explain=not args.no_explain)
    result = pipeline.predict(image, args.text)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

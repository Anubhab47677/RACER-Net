import json
import numpy as np
import pytest
from backend.app.ml.calibration import apply_temperature, load_calibration, CalibrationParameters
from backend.app.ml.inference import PredictionPipeline
from backend.app.ml.model_loader import load_artifacts
from backend.tests.test_inference import synthetic_dir, StubExtractor


def test_temperature_scaling():
    p = np.array([[.98, .02], [.15, .85]])
    q = apply_temperature(p, 2)
    np.testing.assert_allclose(q.sum(1), 1)
    np.testing.assert_array_equal(q.argmax(1), p.argmax(1))
    assert np.all(q.max(1) < p.max(1))
    np.testing.assert_allclose(apply_temperature(p, 1), p)
    assert np.isfinite(apply_temperature([[1, 0]], .05)).all()


def test_invalid_parameters():
    for t in (0, -1, np.nan):
        with pytest.raises(ValueError):
            apply_temperature([[.2, .8]], t)
    with pytest.raises(ValueError):
        CalibrationParameters(1, .4, .8)
    with pytest.raises(ValueError):
        apply_temperature([[.4, .4]], 1)


def calibration_file(directory, threshold=.9):
    path = directory / 'calibration/calibration_parameters.json'
    path.write_text(json.dumps({k: {'temperature': 2, 'confidence_threshold': threshold,
                                   'target_validation_coverage': .8}
                               for k in ('racer_full_42', 'B4D_Equal_Fusion_42')}))
    return path


def test_calibration_lookup(synthetic_dir):
    path = calibration_file(synthetic_dir)
    assert load_calibration('equal', 42, path).temperature == 2
    with pytest.raises(ValueError, match='Missing calibration'):
        load_calibration('racer_full', 123, path)


@pytest.mark.parametrize('threshold,accepted', [(.9, False), (.8, True)])
def test_pipeline_calibration(synthetic_dir, threshold, accepted):
    pipe = PredictionPipeline(artifacts=load_artifacts(model_dir=synthetic_dir), extractor=StubExtractor(),
                              calibrate=True, explain=True, calibration_path=calibration_file(synthetic_dir, threshold))
    result = pipe.predict_features(np.zeros((1, 2048)), np.zeros((1, 768)))
    assert result['calibrated'] is True and result['accepted'] is accepted
    assert result['raw_label'] == 0
    assert result['model_prediction'] == 'potentially_misleading'
    assert result['prediction'] == ('potentially_misleading' if accepted else 'uncertain')
    assert result['confidence'] == pytest.approx(1 / (1 + np.exp(-2)))
    assert result['raw_confidence'] == pytest.approx(1 / (1 + np.exp(-4)))
    attr = result['modality_attribution']
    assert attr['image_effect'] == pytest.approx(0)
    assert attr['text_effect'] == pytest.approx(0)
    json.dumps(result, allow_nan=False)

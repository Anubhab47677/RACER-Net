"""Contract and boundary tests using injected, deterministic inference."""
from io import BytesIO
from PIL import Image
import pytest
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.services.prediction_service import PredictionService
from backend.app.services.research_service import ResearchService
from backend.app.core.config import MAX_TEXT_LENGTH, MAX_REQUEST_BYTES
from backend.tests.test_api_smoke import DummyPipeline, image_bytes, post


def make_client(tmp_path, factory= lambda m,s,d: DummyPipeline(m,s)):
    return TestClient(create_app(PredictionService(factory=factory), ResearchService(tmp_path)))


def picture(fmt, mode='RGB'):
    b = BytesIO()
    Image.new(mode, (32, 32)).save(b, format=fmt)
    return b.getvalue()


def assert_contract(result, model, seed):
    assert result['model'] == model and result['seed'] == seed
    assert result['calibrated'] is True
    for field in ('probabilities', 'raw_probabilities', 'fusion_weights'):
        assert sum(result[field].values()) == pytest.approx(1, abs=1e-6)
    for field in ('probabilities', 'raw_probabilities'):
        assert all(0 <= v <= 1 for v in result[field].values())
    assert result['confidence'] == pytest.approx(max(result['probabilities'].values()))
    assert result['raw_confidence'] == pytest.approx(max(result['raw_probabilities'].values()))
    label = 'misleading' if result['raw_label'] == 0 else 'authentic'
    assert result['raw_probabilities'][label] == pytest.approx(result['raw_confidence'])
    assert result['model_prediction'] == ('potentially_misleading' if label == 'misleading' else 'likely_authentic')
    assert result['accepted'] == (result['confidence'] >= result['calibration']['confidence_threshold'])
    assert result['prediction'] == (result['model_prediction'] if result['accepted'] else 'uncertain')
    if model == 'equal':
        assert result['modality_reliability'] is None
        assert result['fusion_weights'] == pytest.approx({'image': .5, 'text': .5})
    else:
        assert all(0 <= v <= 1 for v in result['modality_reliability'].values())
    a = result['modality_attribution']
    assert a['target_raw_label'] == result['raw_label']
    assert a['probability_space'] == 'uncalibrated'
    assert a['full_probability'] == pytest.approx(result['raw_confidence'])
    for m in ('image', 'text'):
        assert a[m+'_effect'] == pytest.approx(a['full_probability']-a['without_'+m+'_probability'], abs=1e-6)


@pytest.mark.parametrize('model,seed', [('racer_full',42),('racer_full',123),('racer_full',2026),('equal',42)])
def test_supported_combinations(tmp_path, model, seed):
    with make_client(tmp_path) as c:
        r = post(c, model=model, seed=seed)
        assert r.status_code == 200, r.text
        assert_contract(r.json(), model, seed)


@pytest.mark.parametrize('fmt,mode', [('PNG','RGBA'),('JPEG','RGB'),('WEBP','RGB')])
def test_image_formats(tmp_path, fmt, mode):
    with make_client(tmp_path) as c:
        assert post(c, image=picture(fmt,mode)).status_code == 200


@pytest.mark.parametrize('data', [b'', b'invalid', picture('GIF'), picture('BMP'), image_bytes()[:20]])
def test_bad_images_never_load_model(tmp_path, data):
    def fail(*args):
        pytest.fail('Invalid input should not initialize a model')
    with make_client(tmp_path,fail) as c:
        assert post(c,image=data).status_code == 422
        assert c.get('/api/health').json()['model_status'] == 'not_loaded'


@pytest.mark.parametrize('fields', [{'text':' '},{'text':'x'*(MAX_TEXT_LENGTH+1)},{'model':'unknown'},{'seed':'abc'},{'model':'equal','seed':2026}])
def test_invalid_fields(tmp_path, fields):
    with make_client(tmp_path) as c:
        assert post(c,**fields).status_code == 422
        assert c.get('/api/health').json()['model_status'] == 'not_loaded'


def test_required_fields(tmp_path):
    with make_client(tmp_path) as c:
        assert c.post('/api/predict',data={'text':'caption'}).status_code == 422
        assert c.post('/api/predict',files={'image':('a.png',image_bytes())}).status_code == 422


def test_chunked_body_limit(tmp_path):
    def chunks():
        for _ in range(MAX_REQUEST_BYTES//65536+2):
            yield b'x'*65536
    with make_client(tmp_path) as c:
        r = c.post('/api/predict',content=chunks(),headers={'Content-Type':'application/octet-stream'})
        assert r.status_code == 413


def test_lazy_cache_and_switch(tmp_path):
    loaded=[]
    def factory(m,s,d):
        loaded.append((m,s)); return DummyPipeline(m,s)
    with make_client(tmp_path,factory) as c:
        assert c.get('/api/health').status_code == 200 and not loaded
        assert post(c).status_code == post(c).status_code == 200
        assert loaded == [('racer_full',42)]
        assert post(c,model='equal').status_code == 200
        assert loaded[-1] == ('equal',42)
        assert c.get('/api/health').json()['loaded_model'] == 'equal'


def test_initialization_retry(tmp_path):
    attempts=[]
    def factory(m,s,d):
        attempts.append(1)
        if len(attempts)==1: raise RuntimeError('private failure')
        return DummyPipeline(m,s)
    with make_client(tmp_path,factory) as c:
        assert post(c).status_code == 503
        assert post(c).status_code == 200
        assert c.get('/api/health').json()['model_status'] == 'ready'


def test_inference_error_is_sanitized(tmp_path):
    class Broken:
        def predict(self,*args): raise RuntimeError('secret internal path')
    with make_client(tmp_path,lambda *args: Broken()) as c:
        r=post(c)
        assert r.status_code == 500 and 'secret internal path' not in r.text


def test_malformed_response_rejected(tmp_path):
    class Broken:
        def predict(self,*args): return {'prediction':'wrong'}
    with make_client(tmp_path,lambda *args: Broken()) as c:
        assert post(c).status_code == 500


def test_research_missing_and_private(tmp_path):
    with make_client(tmp_path) as c:
        catalog=c.get('/api/research/reports').json()['reports']
        assert catalog and not any(r['available'] for r in catalog)
        for key in ('calibration','unknown','private_predictions'):
            assert c.get('/api/research/reports/'+key).status_code == 404


def test_research_malformed(tmp_path):
    p=tmp_path/'phase6/calibration_summary.csv'; p.parent.mkdir()
    p.write_text('model,ece,ece\nracer_full,0.1,0.2\n')
    with make_client(tmp_path) as c:
        assert c.get('/api/research/reports/calibration').status_code == 500


def test_disallowed_origin(tmp_path):
    with make_client(tmp_path) as c:
        r=c.options('/api/predict',headers={'Origin':'https://untrusted.example','Access-Control-Request-Method':'POST'})
        assert r.status_code == 400 and 'access-control-allow-origin' not in r.headers

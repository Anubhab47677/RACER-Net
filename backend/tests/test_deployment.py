from fastapi.testclient import TestClient
import pytest
from backend.app.deployment import create_deployment_app
from backend.app.services.prediction_service import PredictionService
from backend.app.services.research_service import ResearchService
from backend.tests.test_api_smoke import DummyPipeline, post


@pytest.fixture
def demo(tmp_path):
    dist=tmp_path/'frontend/dist'; dist.mkdir(parents=True)
    (dist/'index.html').write_text('<html><body>RACER-Net demo</body></html>')
    (dist/'assets').mkdir(); (dist/'assets/app.js').write_text('console.log("demo")')
    results=tmp_path/'results'; (results/'phase6').mkdir(parents=True)
    (results/'phase6/calibration_summary.csv').write_text('model,ece\nracer_full,0.1\n')
    (tmp_path/'models').mkdir(); (tmp_path/'models/private.pt').write_text('private')
    return TestClient(create_deployment_app(dist, PredictionService(factory=lambda m,s,d:DummyPipeline(m,s)), ResearchService(results)))


def test_single_origin(demo):
    r=demo.get('/'); assert r.status_code==200 and 'RACER-Net demo' in r.text
    assert demo.get('/assets/app.js').status_code==200
    assert demo.get('/api/health').json()['status']=='ok'
    assert demo.get('/docs').status_code==200
    assert demo.get('/openapi.json').status_code==200


def test_predict_on_same_origin(demo):
    r=post(demo); assert r.status_code==200, r.text
    assert r.json()['calibrated'] is True
    assert post(demo,image=b'bad image').status_code==422


def test_reports_and_private_files(demo):
    assert demo.get('/api/research/reports/calibration').json()['rows']==[{'model':'racer_full','ece':.1}]
    for path in ('/api/research/reports/private_predictions','/api/not-real','/models/private.pt','/results/phase6/calibration_summary.csv','/assets/missing.js','/assets/%2e%2e/%2e%2e/models/private.pt'):
        assert demo.get(path).status_code==404, path


def test_missing_build(tmp_path):
    with pytest.raises(RuntimeError,match='Frontend build missing'):
        create_deployment_app(tmp_path)

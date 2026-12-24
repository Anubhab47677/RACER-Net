"""Opt-in test of actual local trained artifacts; no ground-truth claim."""
import os
import pytest
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.tests.test_api_smoke import image_bytes
from backend.tests.test_api_contract import assert_contract

@pytest.mark.skipif(os.getenv('RACER_RUN_REAL_API') != '1', reason='Set RACER_RUN_REAL_API=1 to test local model artifacts')
@pytest.mark.parametrize('model,seed',[('racer_full',42),('equal',42)])
def test_real_prediction_api(model,seed):
    with TestClient(create_app()) as c:
        assert c.get('/api/health').json()['model_status']=='not_loaded'
        r=c.post('/api/predict',files={'image':('test.png',image_bytes(),'image/png')},data={'text':'An example caption for an integration test.','model':model,'seed':seed})
        assert r.status_code==200,r.text
        assert_contract(r.json(),model,seed)
        assert c.get('/api/health').json()['model_status']=='ready'

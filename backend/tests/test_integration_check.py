"""Exercise the checker against the real API routes with synthetic model outputs."""
import httpx
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.services.prediction_service import PredictionService
from backend.app.services.research_service import ResearchService, REPORTS
from backend.tests.test_api_smoke import DummyPipeline
from scripts.check_integration import check, validate_prediction

class Pipeline(DummyPipeline):
    def predict(self,image,text):
        return super().predict(image,'caption')

class SimulatedTransport:
    # Simulates frontend forwarding /api/*; not an actual Vite/browser test.
    def __init__(self, app): self.client=TestClient(app)
    def get(self,url,**kwargs):
        u=httpx.URL(url)
        if u.path=='/':
            return httpx.Response(200,headers={'content-type':'text/html'},text='<html></html>',request=httpx.Request('GET',url))
        return self.client.get(u.path,**kwargs)
    def post(self,url,**kwargs):
        kwargs.pop('timeout',None)
        return self.client.post(httpx.URL(url).path,**kwargs)

def test_checker_full_flow(tmp_path):
    for name in REPORTS.values():
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('model,macro_f1\nracer_full,0.8\n')
    app=create_app(PredictionService(factory=lambda m,s,d:Pipeline(m,s)),ResearchService(tmp_path))
    check(SimulatedTransport(app),real=True,require_reports=True)

def test_missing_reports_fail_strict_mode(tmp_path):
    app=create_app(PredictionService(factory=lambda m,s,d:Pipeline(m,s)),ResearchService(tmp_path))
    with pytest.raises(RuntimeError,match='Export missing'):
        check(SimulatedTransport(app),require_reports=True)

def test_prediction_contract_detects_bad_confidence():
    data=DummyPipeline('racer_full',42).predict(Image.new('RGB',(1,1)),'caption')
    data['confidence']=.99
    with pytest.raises(RuntimeError,match='Confidence mismatch'):
        validate_prediction(data,'racer_full',42)

from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.services.prediction_service import PredictionService
from backend.app.services.research_service import ResearchService


def image_bytes():
    b = BytesIO()
    Image.new("RGB", (32, 32)).save(b, format="PNG")
    return b.getvalue()

class DummyPipeline:
    def __init__(self, model, seed):
        self.model, self.seed = model, seed
    def predict(self, image, text):
        assert image.mode == "RGB" and text == "caption"
        return {"model":self.model,"seed":self.seed,"prediction":"uncertain",
                "model_prediction":"potentially_misleading","raw_label":0,
                "probabilities":{"authentic":.3,"misleading":.7},"raw_probabilities":{"authentic":.1,"misleading":.9},
                "confidence":.7,"raw_confidence":.9,"calibrated":True,"accepted":False,
                "calibration":{"temperature":2.,"confidence_threshold":.8,"target_validation_coverage":.8},
                "logits":{"authentic":-1.,"misleading":1.},"fusion_weights":{"image":.5,"text":.5},
                "modality_reliability":None if self.model=="equal" else {"image":.8,"text":.8},
                "modality_attribution":{"method":"standardized_mean_occlusion","probability_space":"uncalibrated",
                    "target_raw_label":0,"full_probability":.9,"without_image_probability":.6,"without_text_probability":.7,
                    "image_effect":.3,"text_effect":.2,"disclaimer":"Not causal"},"disclaimer":"Research only"}


def client(tmp_path, factory=lambda model, seed, device: DummyPipeline(model, seed)):
    return TestClient(create_app(PredictionService(factory=factory), ResearchService(tmp_path)))


def post(c, image=None, **fields):
    return c.post("/api/predict", files={"image":("sample.png",image_bytes() if image is None else image,"image/png")}, data={"text":"caption", **fields})


def test_health_and_docs(tmp_path):
    c=client(tmp_path)
    assert c.get("/docs").status_code == 200
    assert c.get("/api/health").json()["model_status"] == "not_loaded"


def test_predict_and_health(tmp_path):
    c=client(tmp_path)
    r=post(c)
    assert r.status_code == 200, r.text
    assert r.json()["prediction"] == "uncertain" and r.json()["calibrated"] is True
    assert c.get("/api/health").json()["model_status"] == "ready"


def test_invalid_inputs(tmp_path):
    c=client(tmp_path)
    assert post(c,image=b"invalid").status_code == 422
    assert post(c,text="   ").status_code == 422
    assert post(c,model="equal",seed=123).status_code == 422
    assert post(c,model="equal",seed=42).json()["modality_reliability"] is None


def test_size_limit(tmp_path):
    c=client(tmp_path)
    assert post(c,image=b"x"*(10*1024*1024+1)).status_code == 413
    assert post(c,image=b"x"*(11*1024*1024)).status_code == 413


def test_artifact_failure(tmp_path):
    def fail(*args):
        raise FileNotFoundError("private path")
    c=client(tmp_path,fail)
    r=post(c)
    assert r.status_code == 503 and "private path" not in r.text
    assert c.get("/api/health").json()["model_status"] == "error"


def test_research(tmp_path):
    p=tmp_path/"phase6/calibration_summary.csv"
    p.parent.mkdir()
    p.write_text("model,ece,nll\nracer_full,0.1,NaN\n")
    c=client(tmp_path)
    assert c.get("/api/research/reports").status_code == 200
    r=c.get("/api/research/reports/calibration")
    assert r.json()["rows"] == [{"model":"racer_full","ece":.1,"nll":None}]
    assert c.get("/api/research/reports/unknown").status_code == 404


def test_cors(tmp_path):
    c=client(tmp_path)
    r=c.options("/api/predict",headers={"Origin":"http://localhost:5173","Access-Control-Request-Method":"POST"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"

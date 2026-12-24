from fastapi import APIRouter, Request
from ..core.config import MODEL_SEEDS

router = APIRouter(tags=["Health"])

@router.get("/health")
def health(request: Request):
    return {"status": "ok", "service": "RACER-Net", "supported_models": MODEL_SEEDS,
            **request.app.state.prediction_service.status()}

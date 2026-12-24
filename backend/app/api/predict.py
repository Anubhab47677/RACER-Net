import logging
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from pydantic import ValidationError
from ..core.config import MAX_IMAGE_BYTES, MAX_TEXT_LENGTH, MODEL_SEEDS
from ..schemas.response import PredictionResponse
from ..services.prediction_service import ModelUnavailable
from ..utils.image_utils import decode_image, InvalidImage

router = APIRouter(tags=["Prediction"])
logger = logging.getLogger(__name__)

@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, image: UploadFile = File(...), text: str = Form(...),
                  model: str = Form("racer_full"), seed: int = Form(42)):
    try:
        text = text.strip()
        if not text or len(text) > MAX_TEXT_LENGTH:
            raise HTTPException(422, f"Caption must contain 1–{MAX_TEXT_LENGTH} characters")
        if model not in MODEL_SEEDS or seed not in MODEL_SEEDS[model]:
            raise HTTPException(422, "Unsupported model/seed combination")
        data = await image.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image exceeds 10 MiB")
        try:
            decoded = await run_in_threadpool(decode_image, data)
        except InvalidImage as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            result = await run_in_threadpool(request.app.state.prediction_service.predict,
                                             decoded, text, model, seed)
            return PredictionResponse.model_validate(result)
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(500, "Prediction failed; check server logs") from exc
        finally:
            decoded.close()
    finally:
        await image.close()

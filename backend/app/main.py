from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from .api import health, predict, research
from .core.config import CORS_ORIGINS, MAX_REQUEST_BYTES
from .services.prediction_service import PredictionService
from .services.research_service import ResearchService


class RequestSizeLimit:
    """Bound incoming prediction body before multipart parsing (including chunked requests)."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") not in {"/api/predict", "/api/predict/"}:
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > MAX_REQUEST_BYTES:
                return await JSONResponse({"detail": "Request body too large"}, status_code=413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        replayed = False
        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        return await self.app(scope, replay, send)


def create_app(prediction_service=None, research_service=None):
    app = FastAPI(title="RACER-Net Research API", version="0.7.7",
                  description="Research screening only; not a factual verification service.")
    app.state.prediction_service = prediction_service if prediction_service is not None else PredictionService()
    app.state.research_service = research_service if research_service is not None else ResearchService()
    app.add_middleware(RequestSizeLimit)
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"], allow_credentials=False)
    for module in (health, predict, research):
        app.include_router(module.router, prefix="/api")
    @app.get("/", tags=["Health"])
    def root():
        return {"service": "RACER-Net Research API", "docs": "/docs", "health": "/api/health"}
    return app

app = create_app()

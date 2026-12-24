import logging
from threading import Lock
from ..core.config import DEVICE, MODEL_SEEDS

logger = logging.getLogger(__name__)

class ModelUnavailable(RuntimeError):
    pass


def create_pipeline(model, seed, device):
    # Deferred import: docs and health can load without ML artifacts.
    from ..ml.inference import PredictionPipeline
    return PredictionPipeline(model_name=model, seed=seed, device=device,
                              calibrate=True, explain=True)


class PredictionService:
    def __init__(self, factory=create_pipeline, device=DEVICE):
        self.factory = factory
        self.device = device
        self._lock = Lock()
        self._pipeline = None
        self._key = None
        self._state = "not_loaded"

    def status(self):
        return {"model_status": self._state, "loaded_model": self._key[0] if self._key else None,
                "loaded_seed": self._key[1] if self._key else None, "device": self.device}

    def predict(self, image, text, model, seed):
        if model not in MODEL_SEEDS or seed not in MODEL_SEEDS[model]:
            raise ValueError("Unsupported model/seed combination")
        # One loaded pipeline per process; serialize inference for local CPU/GPU use.
        with self._lock:
            key = (model, seed)
            if self._key != key:
                self._pipeline = None
                self._key = None
                self._state = "loading"
                try:
                    self._pipeline = self.factory(model, seed, self.device)
                except Exception as exc:
                    self._state = "error"
                    logger.exception("Model initialization failed")
                    raise ModelUnavailable("Model artifacts or runtime unavailable; check server logs") from exc
                self._key = key
                self._state = "ready"
            return self._pipeline.predict(image, text)

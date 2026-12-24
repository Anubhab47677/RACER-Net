from typing import Literal
from pydantic import BaseModel, Field

class ClassScores(BaseModel):
    authentic: float = Field(ge=0, le=1)
    misleading: float = Field(ge=0, le=1)

class Logits(BaseModel):
    authentic: float
    misleading: float

class ModalityScores(BaseModel):
    image: float = Field(ge=0, le=1)
    text: float = Field(ge=0, le=1)

class Calibration(BaseModel):
    temperature: float = Field(gt=0)
    confidence_threshold: float = Field(ge=.5, le=1)
    target_validation_coverage: float = Field(gt=0, le=1)

class Attribution(BaseModel):
    method: Literal["standardized_mean_occlusion"]
    probability_space: Literal["uncalibrated"]
    target_raw_label: Literal[0, 1]
    full_probability: float = Field(ge=0, le=1)
    without_image_probability: float = Field(ge=0, le=1)
    without_text_probability: float = Field(ge=0, le=1)
    image_effect: float = Field(ge=-1, le=1)
    text_effect: float = Field(ge=-1, le=1)
    disclaimer: str

class PredictionResponse(BaseModel):
    model: Literal["racer_full", "equal"]
    seed: int
    prediction: Literal["likely_authentic", "potentially_misleading", "uncertain"]
    model_prediction: Literal["likely_authentic", "potentially_misleading"]
    raw_label: Literal[0, 1]
    probabilities: ClassScores
    raw_probabilities: ClassScores
    confidence: float = Field(ge=0, le=1)
    raw_confidence: float = Field(ge=0, le=1)
    calibrated: Literal[True]
    accepted: bool
    calibration: Calibration
    logits: Logits
    fusion_weights: ModalityScores
    modality_reliability: ModalityScores | None
    modality_attribution: Attribution
    disclaimer: str

"""Pydantic schemas for the MedVQA API.

Defines request and response models with validation for the FastAPI endpoints.
"""


from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Request model for the /predict endpoint.

    Attributes:
        question: Clinical question about the image.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Clinical question about the medical image",
        example="Is there a lung nodule in the upper left lobe?",
    )


class PredictResponse(BaseModel):
    """Response model for the /predict endpoint.

    Attributes:
        answer: Generated natural language answer.
        confidence: Calibrated confidence score (0-1).
        uncertainty_flag: Whether the model is uncertain.
        heatmap_path: URL to Grad-CAM overlay if generated.
        latency_ms: Inference time in milliseconds.
    """

    answer: str = Field(..., description="Generated answer to the clinical question")
    confidence: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Calibrated confidence score (null when unavailable, e.g. API mode)",
    )
    uncertainty_flag: bool = Field(
        ..., description="Whether the model is uncertain about its answer"
    )
    heatmap_path: str | None = Field(None, description="Path to Grad-CAM visualization overlay")
    latency_ms: float = Field(..., description="Inference time in milliseconds")
    predictive_entropy: float | None = Field(
        None, description="Predictive entropy of the answer distribution"
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Suggested follow-up questions based on the conversation context",
    )


class BatchItemResult(BaseModel):
    """Per-item outcome of a /predict-batch request.

    Attributes:
        filename: Name of the uploaded image this item refers to.
        status: "ok" when inference succeeded, "error" otherwise.
        result: The prediction, populated only when status is "ok".
        detail: Error message, populated only when status is "error".
    """

    filename: str = Field(..., description="Name of the uploaded image this item refers to")
    status: str = Field(..., description="'ok' when inference succeeded, 'error' otherwise")
    result: PredictResponse | None = Field(
        None, description="Prediction payload, present when status is 'ok'"
    )
    detail: str | None = Field(None, description="Error detail, present when status is 'error'")


class BatchPredictResponse(BaseModel):
    """Response model for the /predict-batch endpoint.

    Attributes:
        count: Number of items processed.
        succeeded: Number of successfully answered items.
        failed: Number of items that could not be answered.
        results: Per-item outcomes, in request order.
    """

    count: int = Field(..., description="Number of items processed")
    succeeded: int = Field(..., description="Number of successful predictions")
    failed: int = Field(..., description="Number of failed items")
    results: list[BatchItemResult] = Field(
        default_factory=list, description="Per-item outcomes, in request order"
    )


class HealthResponse(BaseModel):
    """Response model for the /health endpoint.

    Attributes:
        status: Service status.
        model: Model configuration info.
        vram_gb: Current GPU memory usage.
        device: Active device.
    """

    status: str = Field("ok", description="Service health status")
    model: str = Field(..., description="Model name and configuration")
    vram_gb: float | None = Field(None, description="Current GPU memory usage in GB")
    device: str = Field(..., description="Active inference device")


class SuggestQuestionsResponse(BaseModel):
    """Response model for the /suggest-questions endpoint.

    Attributes:
        questions: List of suggested clinical questions relevant to the uploaded image.
    """

    questions: list[str] = Field(
        ..., description="List of suggested questions relevant to the uploaded image"
    )


class MetricsResponse(BaseModel):
    """Response model for the /metrics endpoint.

    Attributes:
        accuracy: Overall accuracy.
        bleu_4: BLEU-4 score.
        rouge_l_f1: ROUGE-L F1 score.
        ece: Expected Calibration Error.
        brier_score: Brier score for calibration.
        total_samples: Number of evaluation samples.
    """

    accuracy: float | None = Field(None, description="Closed-ended accuracy")
    bleu_4: float | None = Field(None, description="BLEU-4 score")
    rouge_l_f1: float | None = Field(None, description="ROUGE-L F1 score")
    ece: float | None = Field(None, description="Expected Calibration Error")
    brier_score: float | None = Field(None, description="Brier score")
    total_samples: int = Field(0, description="Number of evaluation samples")

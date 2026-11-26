from pydantic import BaseModel, Field


# --- Request schemas ---
class TextRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Raw customer review text to classify (min 3 chars, max 2000 chars)."
    )


# --- Response schemas ---
class SentimentResponse(BaseModel):
    source: str = Field(..., description="Source modality: 'text', 'image', or 'audio'.")
    extracted_text: str = Field(..., description="Processed review text or OCR/ASR extracted text.")
    sentiment: str = Field(..., description="Predicted sentiment label: 'positif', 'negatif', or 'neutre'.")
    confidence: float = Field(..., description="Model confidence score between 0.0 and 1.0.")
    probabilities: dict[str, float] = Field(..., description="Class probability distribution.")
    latency_ms: float = Field(..., description="End-to-end processing latency in milliseconds.")


class HealthResponse(BaseModel):
    status: str = Field("ok", description="API health status.")
    model_loaded: bool = Field(..., description="Whether the sentiment model is loaded in memory.")

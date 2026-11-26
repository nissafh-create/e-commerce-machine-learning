from contextlib import asynccontextmanager
import logging
import time
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from app.classifier import load_model, predict_sentiment
from app.config import (
    ALLOWED_AUDIO_TYPES,
    ALLOWED_IMAGE_TYPES,
    MAX_AUDIO_SIZE_BYTES,
    MAX_IMAGE_SIZE_BYTES,
)
from app.ocr import extract_text_from_image
from app.asr import transcribe_audio
from app.schemas import HealthResponse, SentimentResponse, TextRequest

# --- Logging setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("sentiment_api")


# --- Lifespan startup handler ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup
    logger.info("Starting API: loading sentiment model...")
    try:
        load_model()
        logger.info("Sentiment model successfully loaded.")
    except Exception as exc:
        logger.error(f"Failed to load model on startup: {exc}")
    yield


app = FastAPI(
    title="Multi-Source Sentiment Classifier API",
    description="Unified sentiment analysis API for text reviews, screenshot images (OCR), and voice notes (ASR).",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for web testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Health check endpoint ---
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check whether the API is running and the machine learning model is loaded in memory."
)
def health_check():
    try:
        model = load_model()
        is_loaded = model is not None
    except Exception:
        is_loaded = False
    return HealthResponse(status="ok", model_loaded=is_loaded)


# --- Text prediction endpoint ---
@app.post(
    "/predict/text",
    response_model=SentimentResponse,
    summary="Predict sentiment from text",
    description="Analyze sentiment directly from a raw customer review text string."
)
def predict_text(request: TextRequest):
    start_time = time.perf_counter()

    sentiment, confidence, probabilities = predict_sentiment(request.text)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return SentimentResponse(
        source="text",
        extracted_text=request.text,
        sentiment=sentiment,
        confidence=confidence,
        probabilities=probabilities,
        latency_ms=latency_ms
    )


# --- Image prediction endpoint ---
@app.post(
    "/predict/image",
    response_model=SentimentResponse,
    summary="Predict sentiment from image",
    description="Extract text from an uploaded screenshot or scan via OCR, then classify its sentiment."
)
async def predict_image(file: UploadFile = File(...)):
    start_time = time.perf_counter()

    # Validate MIME type
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image format '{file.content_type}'. Allowed types: {sorted(ALLOWED_IMAGE_TYPES)}"
        )

    # Read bytes and validate file size
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image file is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image size exceeds 5 MB limit ({len(image_bytes)} bytes)."
        )

    # Perform OCR
    try:
        extracted_text = extract_text_from_image(image_bytes)
    except Exception as exc:
        logger.error(f"OCR failure on file {file.filename}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service temporarily unavailable: OCR engine failed to process the image."
        )

    if not extracted_text or not extracted_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No readable text could be extracted from the image."
        )

    # Sentiment classification
    sentiment, confidence, probabilities = predict_sentiment(extracted_text)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return SentimentResponse(
        source="image",
        extracted_text=extracted_text,
        sentiment=sentiment,
        confidence=confidence,
        probabilities=probabilities,
        latency_ms=latency_ms
    )


# --- Audio prediction endpoint ---
@app.post(
    "/predict/audio",
    response_model=SentimentResponse,
    summary="Predict sentiment from audio",
    description="Transcribe voice review via ASR (Whisper on Groq), then classify its sentiment."
)
async def predict_audio(file: UploadFile = File(...)):
    start_time = time.perf_counter()

    # Normalize content type check (some browsers send audio/mp3 instead of audio/mpeg)
    content_type = file.content_type or ""
    if content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format '{content_type}'. Allowed types: {sorted(ALLOWED_AUDIO_TYPES)}"
        )

    # Read bytes and validate file size
    audio_bytes = await file.read()
    if len(audio_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded audio file is empty."
        )

    if len(audio_bytes) > MAX_AUDIO_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio size exceeds 10 MB limit ({len(audio_bytes)} bytes)."
        )

    # Perform ASR transcription
    try:
        transcription = transcribe_audio(audio_bytes, filename=file.filename or "audio.mp3")
    except Exception as exc:
        logger.error(f"ASR failure on file {file.filename}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service temporarily unavailable: Speech recognition service failed."
        )

    if not transcription or not transcription.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No speech could be transcribed from the audio file."
        )

    # Sentiment classification
    sentiment, confidence, probabilities = predict_sentiment(transcription)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return SentimentResponse(
        source="audio",
        extracted_text=transcription,
        sentiment=sentiment,
        confidence=confidence,
        probabilities=probabilities,
        latency_ms=latency_ms
    )

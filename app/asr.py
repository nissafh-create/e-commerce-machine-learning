import io
import logging
from groq import Groq

from app.config import GROQ_API_KEY

logger = logging.getLogger(__name__)


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.mp3") -> str:
    """Transcribe speech from audio bytes using Groq Whisper API (whisper-large-v3-turbo)."""
    if not GROQ_API_KEY:
        logger.error("GROQ_API_KEY environment variable is not configured.")
        raise ValueError("GROQ_API_KEY is not set.")

    try:
        client = Groq(api_key=GROQ_API_KEY)

        # Send in-memory audio tuple (filename, bytes) to Groq Whisper
        transcription = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model="whisper-large-v3-turbo",
            language="fr"
        )
        return transcription.text.strip()
    except Exception as exc:
        logger.error(f"ASR transcription failed: {exc}", exc_info=True)
        raise RuntimeError("ASR transcription failed") from exc

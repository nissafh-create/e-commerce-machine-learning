import io
import logging
from PIL import Image, ImageOps
import pytesseract

from app.config import TESSERACT_CMD

logger = logging.getLogger(__name__)

# Configure custom Tesseract binary path if provided in config / .env
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def extract_text_from_image(image_bytes: bytes) -> str:
    """Extract text from raw image bytes using Tesseract OCR with French language model."""
    try:
        # Load image from bytes
        image = Image.open(io.BytesIO(image_bytes))

        # Convert to grayscale
        gray_image = image.convert("L")

        # Optional light contrast enhancement
        enhanced_image = ImageOps.autocontrast(gray_image)

        # Run OCR with French language
        text = pytesseract.image_to_string(enhanced_image, lang="fra")
        return text.strip()
    except Exception as exc:
        logger.error(f"OCR extraction failed: {exc}", exc_info=True)
        raise RuntimeError("OCR extraction failed") from exc

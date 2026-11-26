import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from app.config import MODEL_PATH
from app.text_utils import clean_text

# Global cached model instance
_model: Pipeline | None = None


def load_model() -> Pipeline:
    """Load the trained sentiment pipeline from disk."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run train.py first.")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_sentiment(text: str) -> tuple[str, float, dict[str, float]]:
    """Predict sentiment label, confidence score, and class probabilities for a given text."""
    model = load_model()
    cleaned = clean_text(text)

    # If text has no words left after cleaning, classify with raw text fallback
    input_text = cleaned if cleaned.strip() else text.strip().lower()

    probs = model.predict_proba([input_text])[0]
    classes = model.classes_

    # Map classes to float probabilities rounded to 4 decimals
    prob_dict = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}
    best_index = int(np.argmax(probs))
    best_label = str(classes[best_index])
    confidence = round(float(probs[best_index]), 4)

    return best_label, confidence, prob_dict

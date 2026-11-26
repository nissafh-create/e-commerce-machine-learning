import re
import string

# --- French stop-words configuration ---
# Accents are kept because in French they distinguish meaning and sentiment (e.g., "déçu" vs "decu", "très" vs "tres").
# Negation and intensity words are deliberately preserved because they carry critical sentiment polarity.
SENTIMENT_KEYWORDS = {
    "pas", "ne", "non", "jamais", "rien", "aucun", "aucune",
    "tres", "très", "trop", "plus", "bien", "mal", "sans"
}

FRENCH_STOP_WORDS = {
    "le", "la", "les", "l", "un", "une", "des", "d", "de", "du",
    "et", "a", "à", "au", "aux", "en", "ce", "cette", "ces", "cet",
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
    "notre", "nos", "votre", "vos", "leur", "leurs",
    "dans", "sur", "sous", "par", "pour", "avec", "chez",
    "qui", "que", "quoi", "dont", "ou", "où", "si",
    "est", "sont", "ete", "été", "suis", "es", "sommes", "etes", "êtes",
    "ai", "as", "a", "avons", "avez", "ont", "avoir", "etre", "être"
} - SENTIMENT_KEYWORDS


def clean_text(text: str) -> str:
    """Clean and normalize French review text for sentiment classification."""
    if not text or not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove digits
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation while preserving words and letters with accents
    # Replace punctuation characters with spaces
    for punct in string.punctuation + "«»""''…—–":
        text = text.replace(punct, " ")

    # Tokenize and remove stop words (negations and intensity words are kept)
    tokens = text.split()
    filtered_tokens = [token for token in tokens if token not in FRENCH_STOP_WORDS and len(token) > 1]

    # Collapse multiple spaces into one
    return " ".join(filtered_tokens)

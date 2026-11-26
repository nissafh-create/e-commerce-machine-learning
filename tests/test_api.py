import pytest
from fastapi.testclient import TestClient

from app.text_utils import clean_text


# =====================================================================
# 1. Unit tests for clean_text
# =====================================================================
def test_clean_text_basic_transformations():
    raw = "Bonjour ! Le produit coûte 50€ sur https://example.com/item ..."
    cleaned = clean_text(raw)
    assert "bonjour" in cleaned
    assert "produit" in cleaned
    assert "50" not in cleaned
    assert "http" not in cleaned
    assert "!" not in cleaned


def test_clean_text_preserves_negations_and_intensity():
    # Crucial rule: words like "pas", "ne", "non", "très" must NOT be removed
    raw = "Ce produit n'est pas bon du tout, je ne le recommande absolument pas."
    cleaned = clean_text(raw)
    assert "pas" in cleaned
    assert "ne" in cleaned


def test_clean_text_preserves_accents():
    raw = "Très déçu par la qualité de cet article."
    cleaned = clean_text(raw)
    assert "très" in cleaned or "tres" in cleaned
    assert "déçu" in cleaned


# =====================================================================
# 2. Integration tests for FastAPI endpoints
# =====================================================================
def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_text_positive(client: TestClient):
    payload = {"text": "Produit absolument parfait et livraison très rapide !"}
    response = client.post("/predict/text", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "text"
    assert data["sentiment"] in ["positif", "negatif", "neutre"]
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0
    assert "probabilities" in data
    assert "latency_ms" in data


def test_predict_text_negative(client: TestClient):
    payload = {"text": "Article cassé, service client injoignable, je ne recommande pas du tout."}
    response = client.post("/predict/text", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "text"
    assert data["sentiment"] in ["positif", "negatif", "neutre"]


def test_predict_text_validation_errors(client: TestClient):
    # Too short (< 3 characters) -> 422
    res_short = client.post("/predict/text", json={"text": "a"})
    assert res_short.status_code == 422

    # Missing "text" key -> 422
    res_missing = client.post("/predict/text", json={"wrong_key": "some text"})
    assert res_missing.status_code == 422

    # Wrong data type -> 422
    res_type = client.post("/predict/text", json={"text": 12345})
    assert res_type.status_code == 422


# =====================================================================
# 3. Multimodal endpoints with Mocked OCR & ASR
# =====================================================================
def test_predict_image_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Mock OCR function to return fixed text offline
    monkeypatch.setattr(
        "app.main.extract_text_from_image",
        lambda _bytes: "Livraison rapide et produit parfait !"
    )

    fake_png = b"\x89PNG\r\n\x1a\nfakeimagebytes"
    files = {"file": ("test.png", fake_png, "image/png")}
    response = client.post("/predict/image", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "image"
    assert data["extracted_text"] == "Livraison rapide et produit parfait !"
    assert data["sentiment"] in ["positif", "negatif", "neutre"]


def test_predict_image_errors(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Wrong MIME type -> 415
    files_wrong_type = {"file": ("test.txt", b"plain text", "text/plain")}
    res_415 = client.post("/predict/image", files=files_wrong_type)
    assert res_415.status_code == 415

    # Empty file -> 400
    files_empty = {"file": ("empty.png", b"", "image/png")}
    res_400 = client.post("/predict/image", files=files_empty)
    assert res_400.status_code == 400

    # Oversized file (> 5 MB) -> 413
    big_bytes = b"0" * (6 * 1024 * 1024)
    files_big = {"file": ("big.png", big_bytes, "image/png")}
    res_413 = client.post("/predict/image", files=files_big)
    assert res_413.status_code == 413

    # OCR produces empty string -> 422
    monkeypatch.setattr("app.main.extract_text_from_image", lambda _bytes: "")
    files_valid = {"file": ("test.png", b"somebytes", "image/png")}
    res_422 = client.post("/predict/image", files=files_valid)
    assert res_422.status_code == 422


def test_predict_audio_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Mock ASR function to return fixed transcription offline
    monkeypatch.setattr(
        "app.main.transcribe_audio",
        lambda _bytes, filename="audio.mp3": "Service client exemplaire et très rapide."
    )

    fake_mp3 = b"ID3fakeaudiobytes"
    files = {"file": ("sample.mp3", fake_mp3, "audio/mpeg")}
    response = client.post("/predict/audio", files=files)

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "audio"
    assert data["extracted_text"] == "Service client exemplaire et très rapide."
    assert data["sentiment"] in ["positif", "negatif", "neutre"]


def test_predict_audio_errors(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Wrong MIME type -> 415
    files_wrong_type = {"file": ("test.pdf", b"fake pdf", "application/pdf")}
    res_415 = client.post("/predict/audio", files=files_wrong_type)
    assert res_415.status_code == 415

    # Empty file -> 400
    files_empty = {"file": ("empty.mp3", b"", "audio/mpeg")}
    res_400 = client.post("/predict/audio", files=files_empty)
    assert res_400.status_code == 400

    # Oversized file (> 10 MB) -> 413
    big_bytes = b"0" * (11 * 1024 * 1024)
    files_big = {"file": ("big.mp3", big_bytes, "audio/mpeg")}
    res_413 = client.post("/predict/audio", files=files_big)
    assert res_413.status_code == 413


def test_service_failure_handling(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Simulate ASR failure raising an internal exception -> should return 503 generic message
    def mock_broken_asr(_bytes, filename="audio.mp3"):
        raise RuntimeError("Internal Groq network connection timeout")

    monkeypatch.setattr("app.main.transcribe_audio", mock_broken_asr)

    files = {"file": ("sample.mp3", b"audiocontent", "audio/mpeg")}
    response = client.post("/predict/audio", files=files)

    assert response.status_code == 503
    data = response.json()
    assert "temporarily unavailable" in data["detail"].lower()
    # Check that internal exception details / paths are not leaked to the client
    assert "timeout" not in data["detail"].lower()

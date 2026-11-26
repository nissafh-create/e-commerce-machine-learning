"""End-to-end evaluation script for Text, Image (OCR), and Audio (ASR) channels.

Note:
- Audio evaluation uses Groq API Whisper (requires GROQ_API_KEY in .env).
- Image evaluation uses Tesseract OCR (requires Tesseract-OCR with French 'fra' package installed).
  If Tesseract is not installed on the system, the script displays instructions and proceeds.
"""

import json
from pathlib import Path
import time
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import pytesseract

from app.classifier import load_model, predict_sentiment
from app.config import BASE_DIR, DATASET_DIR, GROQ_API_KEY, TESSERACT_CMD
from app.ocr import extract_text_from_image
from app.asr import transcribe_audio
from app.text_utils import clean_text

OUTPUT_JSON_PATH = BASE_DIR / "evaluation_results.json"


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) using Levenshtein distance on words."""
    r = clean_text(reference).split()
    h = clean_text(hypothesis).split()
    if not r:
        return 0.0 if not h else 1.0

    # Dynamic programming matrix
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j

    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            if r[i - 1] == h[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                substitution = d[i - 1][j - 1] + 1
                insertion = d[i][j - 1] + 1
                deletion = d[i - 1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)

    distance = d[len(r)][len(h)]
    return round(min(1.0, distance / len(r)), 4)


def evaluate_text_channel():
    print("\n" + "=" * 65)
    print("1. EVALUATING TEXT CHANNEL (dataset_sentiment_ecommerce/textes.csv)")
    print("=" * 65)
    df_text = pd.read_csv(DATASET_DIR / "textes.csv")

    latencies = []
    y_true = []
    y_pred = []
    errors = []

    for _, row in df_text.iterrows():
        t0 = time.perf_counter()
        pred_label, conf, _ = predict_sentiment(row["texte"])
        latencies.append((time.perf_counter() - t0) * 1000)

        y_true.append(row["sentiment_ref"])
        y_pred.append(pred_label)

        if pred_label != row["sentiment_ref"]:
            errors.append({
                "id": row["id"],
                "text": row["texte"],
                "expected": row["sentiment_ref"],
                "predicted": pred_label,
            })

    acc = round(accuracy_score(y_true, y_pred), 4)
    f1 = round(f1_score(y_true, y_pred, average="macro"), 4)
    avg_latency = round(sum(latencies) / len(latencies), 2)

    print(f"Accuracy: {acc:.4f} ({acc * 100:.1f}%)")
    print(f"Macro-F1: {f1:.4f}")
    print(f"Average classification latency: {avg_latency} ms")
    print(f"Errors: {len(errors)} / {len(df_text)}")

    return {
        "samples_count": len(df_text),
        "accuracy": acc,
        "macro_f1": f1,
        "avg_latency_ms": avg_latency,
        "errors": errors,
    }


def evaluate_audio_channel():
    print("\n" + "=" * 65)
    print("2. EVALUATING AUDIO CHANNEL (dataset_sentiment_ecommerce/audios.csv)")
    print("=" * 65)

    if not GROQ_API_KEY:
        print("[-] Skipping Audio channel: GROQ_API_KEY is not set.")
        return {"status": "skipped", "reason": "GROQ_API_KEY not configured"}

    df_audio = pd.read_csv(DATASET_DIR / "audios.csv")

    latencies = []
    wers = []
    y_true = []
    y_pred = []
    details = []
    errors = []

    for _, row in df_audio.iterrows():
        # audios.csv references .wav but real files are .mp3
        orig_filename = row["fichier"]
        real_filename = orig_filename.replace(".wav", ".mp3")
        file_path = DATASET_DIR / "audios" / real_filename

        if not file_path.exists():
            print(f"[!] Audio file not found: {file_path}")
            continue

        with open(file_path, "rb") as f:
            audio_bytes = f.read()

        t0 = time.perf_counter()
        try:
            transcription = transcribe_audio(audio_bytes, filename=real_filename)
            pred_label, conf, _ = predict_sentiment(transcription)
            lat = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(lat)
        except Exception as e:
            print(f"[-] ASR error for {real_filename}: {e}")
            continue

        wer = compute_wer(row["transcription_reference"], transcription)
        wers.append(wer)

        y_true.append(row["sentiment_ref"])
        y_pred.append(pred_label)

        item = {
            "file": real_filename,
            "expected_sentiment": row["sentiment_ref"],
            "predicted_sentiment": pred_label,
            "confidence": conf,
            "reference_text": row["transcription_reference"],
            "transcribed_text": transcription,
            "wer": wer,
            "latency_ms": lat,
        }
        details.append(item)

        if pred_label != row["sentiment_ref"]:
            errors.append(item)

        print(f"[{real_filename}] WER: {wer:.2f} | Expected: {row['sentiment_ref']} -> Pred: {pred_label} ({conf*100:.1f}%)")

    acc = round(accuracy_score(y_true, y_pred), 4) if y_true else 0.0
    f1 = round(f1_score(y_true, y_pred, average="macro"), 4) if y_true else 0.0
    avg_wer = round(sum(wers) / len(wers), 4) if wers else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    print(f"\nAudio Accuracy: {acc:.4f} ({acc * 100:.1f}%)")
    print(f"Audio Macro-F1: {f1:.4f}")
    print(f"Average WER: {avg_wer:.4f} ({avg_wer * 100:.1f}%)")
    print(f"Average Pipeline Latency: {avg_latency} ms")
    print(f"Misclassified files: {len(errors)} / {len(details)}")

    return {
        "samples_count": len(details),
        "accuracy": acc,
        "macro_f1": f1,
        "avg_wer": avg_wer,
        "avg_latency_ms": avg_latency,
        "errors": errors,
        "details": details,
    }


def is_tesseract_available() -> bool:
    try:
        if TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def evaluate_image_channel():
    print("\n" + "=" * 65)
    print("3. EVALUATING IMAGE CHANNEL (dataset_sentiment_ecommerce/images.csv)")
    print("=" * 65)

    if not is_tesseract_available():
        print("[-] Tesseract OCR is NOT installed or not detected on this system.")
        print("    To run image evaluation, please install Tesseract OCR with French pack:")
        print("    Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
        print("    and set TESSERACT_CMD in .env (e.g. C:\\Program Files\\Tesseract-OCR\\tesseract.exe)")
        return {
            "status": "skipped",
            "reason": "Tesseract OCR not installed on OS",
            "instructions": "Install Tesseract with French traineddata and set TESSERACT_CMD in .env"
        }

    df_image = pd.read_csv(DATASET_DIR / "images.csv")

    latencies = []
    wers = []
    y_true = []
    y_pred = []
    details = []
    errors = []

    for _, row in df_image.iterrows():
        filename = row["fichier"]
        file_path = DATASET_DIR / "images" / filename

        if not file_path.exists():
            print(f"[!] Image file not found: {file_path}")
            continue

        with open(file_path, "rb") as f:
            image_bytes = f.read()

        t0 = time.perf_counter()
        try:
            extracted_text = extract_text_from_image(image_bytes)
            pred_label, conf, _ = predict_sentiment(extracted_text)
            lat = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(lat)
        except Exception as e:
            print(f"[-] OCR error for {filename}: {e}")
            continue

        wer = compute_wer(row["texte_attendu_ocr"], extracted_text)
        wers.append(wer)

        y_true.append(row["sentiment_ref"])
        y_pred.append(pred_label)

        item = {
            "file": filename,
            "expected_sentiment": row["sentiment_ref"],
            "predicted_sentiment": pred_label,
            "confidence": conf,
            "expected_text": row["texte_attendu_ocr"],
            "extracted_text": extracted_text,
            "wer": wer,
            "latency_ms": lat,
        }
        details.append(item)

        if pred_label != row["sentiment_ref"]:
            errors.append(item)

        print(f"[{filename}] WER: {wer:.2f} | Expected: {row['sentiment_ref']} -> Pred: {pred_label} ({conf*100:.1f}%)")

    acc = round(accuracy_score(y_true, y_pred), 4) if y_true else 0.0
    f1 = round(f1_score(y_true, y_pred, average="macro"), 4) if y_true else 0.0
    avg_wer = round(sum(wers) / len(wers), 4) if wers else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    print(f"\nImage Accuracy: {acc:.4f} ({acc * 100:.1f}%)")
    print(f"Image Macro-F1: {f1:.4f}")
    print(f"Average OCR WER: {avg_wer:.4f} ({avg_wer * 100:.1f}%)")
    print(f"Average Pipeline Latency: {avg_latency} ms")
    print(f"Misclassified images: {len(errors)} / {len(details)}")

    return {
        "samples_count": len(details),
        "accuracy": acc,
        "macro_f1": f1,
        "avg_wer": avg_wer,
        "avg_latency_ms": avg_latency,
        "errors": errors,
        "details": details,
    }


def main():
    # Make sure model is loaded/ready
    load_model()

    text_results = evaluate_text_channel()
    audio_results = evaluate_audio_channel()
    image_results = evaluate_image_channel()

    summary = {
        "text_channel": text_results,
        "audio_channel": audio_results,
        "image_channel": image_results,
    }

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print(f"Summary saved to: {OUTPUT_JSON_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()

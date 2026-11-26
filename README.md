# Multi-Source Sentiment Classifier (E-Commerce Customer Voice)

A cascade multi-modal sentiment classification platform that analyzes customer reviews submitted via **Text**, **Image** (screenshot or scanned ticket), or **Audio** (voice note). 

The system standardizes inputs into plain French text via **OCR** (Tesseract) and **ASR** (Whisper on Groq), then uses a unified **TF-IDF + Logistic Regression** text classifier to predict sentiment (`positif`, `negatif`, or `neutre`). Everything is exposed through a **FastAPI** REST API and an interactive **Streamlit** web app.

---

## 1. System Architecture

```text
+-----------------------------------------------------------------------+
|                           INPUT CHANNELS                              |
+-------------------+-------------------+-------------------------------+
|    Text Input     |    Image Input    |          Audio Input          |
| (Raw form / chat) |  (Scan / Screen)  |     (Voice review note)       |
+---------+---------+---------+---------+---------------+---------------+
          |                   |                         |
          |                   v (OCR)                   v (ASR)
          |           [ Pytesseract + PIL ]     [ Whisper via Groq API ]
          |                   |                         |
          +-------------------+-------------------------+
                              |
                              v
                   +---------------------+
                   |   Clean Text        |
                   |   (French Normal.)  |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   |   TF-IDF (1, 2)     |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   | Logistic Regression |
                   |  (3-class output)   |
                   +----------+----------+
                              |
       +----------------------+----------------------+
       v                                             v
[ FastAPI REST API ]                         [ Streamlit UI App ]
GET  /health                                 - 3 Tabs: Text / Image / Audio
POST /predict/text                           - Sentiment badge (Green/Red/Grey)
POST /predict/image                          - Confidence & Probabilities
POST /predict/audio                          - Latency & Extracted Text
```

---

## 2. Installation & Environment Setup

### 2.1. Create and Activate Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2.2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2.3. Configure Environment Variables (.env)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Edit `.env` to provide your Groq API key and optional Tesseract path:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 2.4. Install Tesseract OCR (for Image processing)
- **Windows:** Download and run the installer from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). Check the box for **French language data** (`fra.traineddata`). Set the binary path in `.env` under `TESSERACT_CMD`.
- **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt update
  sudo apt install tesseract-ocr tesseract-ocr-fra
  ```

> **Note on Dataset Audio Files:** `audios.csv` refers to filenames with `.wav` extensions (e.g. `A01.wav`), but the actual audio files provided in `dataset_sentiment_ecommerce/audios/` are `.mp3` files (`A01.mp3`). The system dynamically handles this extension mapping.

---

## 3. Usage & Execution Commands

### Train the Model & Generate Evaluation Artifacts
```bash
python train.py
```
This trains the TF-IDF + Logistic Regression pipeline, evaluates it with an 80/20 train/test split and 4-fold cross-validation, saves the confusion matrix to `models/confusion_matrix.png`, and serializes the final model to `models/sentiment_model.joblib`.

### Run Automated Unit & Integration Tests (Mocked offline)
```bash
pytest -q
```
All tests run 100% offline using monkeypatching for OCR and ASR modules.

### Start the FastAPI Server
```bash
uvicorn app.main:app --reload
```
- API Base URL: `http://127.0.0.1:8000`
- Interactive Swagger documentation: `http://127.0.0.1:8000/docs`
- Alternative ReDoc documentation: `http://127.0.0.1:8000/redoc`

### Start the Streamlit Test Web Application
```bash
streamlit run streamlit_app.py
```
Opens in browser at `http://localhost:8501`.

### Run End-to-End Pipeline Evaluation
```bash
python evaluate_pipelines.py
```
Runs real evaluations across text, audio (Whisper), and image (OCR) datasets, computes Word Error Rate (WER), accuracy, and macro-F1, and outputs `evaluation_results.json`.

---

## 4. Real Experimental Results

From real runs on `dataset_sentiment_ecommerce`:

| Pipeline / Channel | Metric | Value | Observations |
| :--- | :--- | :--- | :--- |
| **Text (Split 80/20)** | Accuracy | **60.0%** | Test set is small (5 samples); Macro-F1 = 0.61 |
| **Text (4-Fold CV)** | Accuracy / Macro-F1 | **33.3% / 0.289** | Strict cross-validation highlights vocabulary sparsity |
| **Text (Final Model)** | Full Fit Accuracy | **100.0%** | Model memorizes and extracts key polarity terms |
| **Audio Channel (ASR)** | End-to-End Accuracy | **88.9% (8/9)** | Groq Whisper WER is **2.98%**; average latency **1504 ms** |
| **Image Channel (OCR)** | End-to-End Accuracy | **77.8% (7/9)** | Tesseract OCR average WER is **40.9%**; average latency **421 ms**; Macro-F1 **0.775** |

### Top Predictive Words Learned by Logistic Regression:
- **`negatif`**: `pas`, `ne`, `non`, `deux`, `erreur`
- **`neutre`**: `comme`, `comme indiqué`, `indiqué`, `indiqué notice`, `fonctionne comme`
- **`positif`**: `qualité`, `boutique`, `aussi ravi`, `boutique toujours`, `aussi`

### Known Limitations:
1. **Tiny Dataset (24 texts)**: With only 8 samples per class, n-gram TF-IDF has limited vocabulary overlap on unseen reviews. Words like `mécontent` or `inutilisable` from `A05.mp3` were absent in training texts, leading to lower confidence.
2. **Cascade Error Propagation**: If OCR produces garbled text or ASR mishears a negative prefix, the error directly impacts the downstream text classifier.

---

## 5. Technical Decisions & Justifications

1. **TF-IDF + Logistic Regression:**
   - Simple, fast, deterministic, and lightweight (no GPU required).
   - Highly interpretable coefficients (enables displaying the most predictive words per class).
   - Produces calibrated class probability estimates (`predict_proba`) for confidence scoring.
2. **Groq Cloud Whisper (`whisper-large-v3-turbo`):**
   - Near-instantaneous French speech-to-text transcription (~800 ms per file) without demanding gigabytes of local VRAM.
3. **Pytesseract + Pillow:**
   - Standard open-source OCR tool for desktop/server applications; preprocessed with grayscale and contrast auto-balancing.
4. **FastAPI & Pydantic:**
   - Native input validation (character length, MIME types, file sizes).
   - Strict HTTP response codes (`400` empty file, `413` file too large, `415` unsupported media type, `422` validation error, `503` upstream service failure).
   - Automatic OpenAPI (Swagger) documentation generation.
5. **Streamlit:**
   - Fast, clean, reactive user interface for live oral demonstrations.

---

## 6. Screenshots

Add the demonstration screenshots to the `screenshots/` directory:
- Swagger UI Documentation: `screenshots/swagger.png`
- Streamlit Text Tab: `screenshots/streamlit_text.png`
- Streamlit Image Tab (OCR): `screenshots/streamlit_image.png`
- Streamlit Audio Tab (ASR): `screenshots/streamlit_audio.png`

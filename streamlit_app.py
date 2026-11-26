import requests
import streamlit as st

# --- Configuration ---
API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Multi-Source Sentiment Classifier",
    page_icon="🛍️",
    layout="centered"
)

# --- Title and Header ---
st.title("🛍️ Multi-Source Sentiment Classifier")
st.caption("Cascade Architecture: Text / OCR Image / Voice Audio ➔ Classifier")

# --- Health status check ---
try:
    health_resp = requests.get(f"{API_BASE_URL}/health", timeout=2)
    if health_resp.status_code == 200 and health_resp.json().get("model_loaded"):
        st.success("🟢 API and Sentiment Model are operational.")
    else:
        st.warning("⚠️ API is reachable but model is not loaded.")
except Exception:
    st.error("🔴 API is offline. Make sure to run `uvicorn app.main:app --reload` on port 8000.")


def display_prediction(result: dict):
    # --- Display prediction results ---
    sentiment = result.get("sentiment", "neutre")
    confidence = float(result.get("confidence", 0.0))
    latency = result.get("latency_ms", 0.0)
    probabilities = result.get("probabilities", {})
    extracted_text = result.get("extracted_text", "")

    # Badge styling
    badge_colors = {
        "positif": ("🟢 POSITIF", "#d4edda", "#155724"),
        "negatif": ("🔴 NÉGATIF", "#f8d7da", "#721c24"),
        "neutre": ("⚪ NEUTRE", "#e2e3e5", "#383d41"),
    }
    badge_label, bg_color, text_color = badge_colors.get(
        sentiment, ("⚪ NEUTRE", "#e2e3e5", "#383d41")
    )

    st.markdown(
        f"""
        <div style="background-color: {bg_color}; color: {text_color}; padding: 12px;
                    border-radius: 8px; font-weight: bold; font-size: 1.2rem; text-align: center; margin: 15px 0;">
            {badge_label} (Confidence: {confidence * 100:.1f}%)
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(f"⏱️ **Latency:** `{latency} ms`")
    if result.get("source") in ["image", "audio"]:
        st.info(f"📝 **Extracted Text:**\n\n> {extracted_text}")

    st.write("📊 **Class Probabilities:**")
    col1, col2, col3 = st.columns(3)
    col1.metric("Positif", f"{probabilities.get('positif', 0.0) * 100:.1f}%")
    col2.metric("Neutre", f"{probabilities.get('neutre', 0.0) * 100:.1f}%")
    col3.metric("Négatif", f"{probabilities.get('negatif', 0.0) * 100:.1f}%")
    st.progress(min(max(confidence, 0.0), 1.0))


# --- Tabs for Modalities ---
tab_text, tab_image, tab_audio = st.tabs(["📝 Text Review", "🖼️ Image (OCR)", "🎙️ Audio (ASR)"])

# --- Tab 1: Text ---
with tab_text:
    user_text = st.text_area(
        "Enter customer review text:",
        placeholder="Produit conforme à la description, livraison super rapide !"
    )
    if st.button("Classify Text", key="btn_text"):
        if not user_text or len(user_text.strip()) < 3:
            st.warning("Please enter at least 3 characters.")
        else:
            try:
                res = requests.post(f"{API_BASE_URL}/predict/text", json={"text": user_text})
                if res.status_code == 200:
                    display_prediction(res.json())
                else:
                    st.error(f"Error {res.status_code}: {res.json().get('detail', res.text)}")
            except Exception as e:
                st.error(f"Failed to connect to API: {e}")

# --- Tab 2: Image ---
with tab_image:
    uploaded_image = st.file_uploader("Upload review image (PNG, JPG):", type=["png", "jpg", "jpeg"])
    if uploaded_image and st.button("Extract & Classify Image", key="btn_image"):
        try:
            files = {"file": (uploaded_image.name, uploaded_image.getvalue(), uploaded_image.type)}
            res = requests.post(f"{API_BASE_URL}/predict/image", files=files)
            if res.status_code == 200:
                display_prediction(res.json())
            else:
                st.error(f"Error {res.status_code}: {res.json().get('detail', res.text)}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")

# --- Tab 3: Audio ---
with tab_audio:
    uploaded_audio = st.file_uploader("Upload voice review (MP3, WAV):", type=["mp3", "wav", "ogg"])
    if uploaded_audio and st.button("Transcribe & Classify Audio", key="btn_audio"):
        try:
            files = {"file": (uploaded_audio.name, uploaded_audio.getvalue(), uploaded_audio.type or "audio/mpeg")}
            res = requests.post(f"{API_BASE_URL}/predict/audio", files=files)
            if res.status_code == 200:
                display_prediction(res.json())
            else:
                st.error(f"Error {res.status_code}: {res.json().get('detail', res.text)}")
        except Exception as e:
            st.error(f"Failed to connect to API: {e}")

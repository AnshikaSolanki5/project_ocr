import streamlit as st
import cv2
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Prescription Medicine Extractor",
    page_icon="💊",
    layout="wide",
)

# ===============================
# CUSTOM CSS STYLING
# ===============================
st.markdown("""
    <style>
        /* Keep clean white background */
        [data-testid="stAppViewContainer"] {
            background-color: #ffffff !important;
        }

        /* Sidebar optional soft gradient */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8f9fa, #ffffff);
        }

        /* Title Styling */
        h1 {
            color: #0077b6;
            text-align: center;
            font-size: 2.5rem !important;
            margin-bottom: 0.5em;
        }

        /* Subtitle */
        .subtitle {
            text-align: center;
            font-size: 1.2rem;
            color: #444;
            margin-bottom: 2em;
        }

        /* Prediction Card */
        .prediction-card {
            background-color: #fdfdfd;
            padding: 20px;
            border-radius: 16px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.06);
            margin-bottom: 25px;
            transition: all 0.3s ease-in-out;
        }

        .prediction-card:hover {
            transform: scale(1.02);
            box-shadow: 0 8px 18px rgba(0,0,0,0.1);
        }

        /* Predicted text */
        .pred-text {
            font-size: 1.1rem;
            color: #023047;
            font-weight: 600;
        }

        /* Footer note */
        .footer {
            text-align: center;
            color: gray;
            font-size: 0.9rem;
            margin-top: 2em;
        }
    </style>
""", unsafe_allow_html=True)

# ===============================
# TITLE
# ===============================
st.markdown("<h1>💊 Prescription Medicine Extractor</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a handwritten doctor’s prescription — automatically detect and recognize medicines using handwriting recognition.</p>', unsafe_allow_html=True)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource(show_spinner=True)
def load_trocr_model():
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    return processor, model

processor, model = load_trocr_model()
st.success("✅ Ready for prediction.")

# ===============================
# UPLOAD IMAGE
# ===============================
uploaded_file = st.file_uploader("📤 Upload Prescription Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = np.array(Image.open(uploaded_file).convert("RGB"))
    st.image(image, caption="🩺 Uploaded Prescription", use_container_width=True)

    with st.spinner("🔍 Performing segmentation..."):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.fastNlMeansDenoising(gray, h=20)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY_INV, 3, 20)
        kernel = np.ones((1, 35), np.uint8)
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sorted_contours = sorted(contours, key=lambda ctr: cv2.boundingRect(ctr)[1])

    st.subheader("📋 Predicted Medicines")
    predictions = []

    # Prediction Loop
    for idx, ctr in enumerate(sorted_contours, start=1):
        x, y, w, h = cv2.boundingRect(ctr)
        if w > 50 and h > 25:
            line_crop = image[y:y+h, x:x+w]
            pil_img = Image.fromarray(line_crop)
            pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values)
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            predictions.append((idx, text, pil_img))

    if predictions:
        for idx, text, pil_img in predictions:
            col1, col2 = st.columns([1.2, 2])
            with col1:
                st.image(pil_img, caption=f"Line {idx}", use_container_width=True)
            with col2:
                st.markdown(f"""
                    <div class="prediction-card">
                        <p class="pred-text">🧠 <b>Prediction {idx}:</b> {text}</p>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ No clear lines detected. Try another image or improve contrast.")

# ===============================
# FOOTER
# ===============================
st.markdown('<p class="footer"> Built by <b>Anshika Solanki</b> </p>', unsafe_allow_html=True)

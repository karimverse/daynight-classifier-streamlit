
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pickle

from skimage.feature import hog
from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Day & Night Classifier",
    page_icon="🌗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "day_night_model.h5"
SCALER_PATH = BASE_DIR / "scaler.pkl"


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background: #edf5ff;
    font-family: 'DM Sans', sans-serif;
    color: #10213b;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}


/* =====================================================
   HERO
===================================================== */

.hero {
    position: relative;
    height: 390px;
    overflow: hidden;
    border-radius: 28px;

    background:
        radial-gradient(circle at 8% 12%, white 0 2px, transparent 3px),
        radial-gradient(circle at 20% 20%, white 0 2px, transparent 3px),
        radial-gradient(circle at 30% 8%, white 0 2px, transparent 3px),
        radial-gradient(circle at 12% 45%, white 0 2px, transparent 3px),
        radial-gradient(circle at 38% 30%, white 0 2px, transparent 3px),
        radial-gradient(circle at 45% 15%, white 0 2px, transparent 3px),
        linear-gradient(
            132deg,
            #06152d 0%,
            #06152d 48%,
            #b7dcf9 48.3%,
            #d8edff 100%
        );

    box-shadow: 0 15px 40px rgba(16, 49, 96, .15);
}


/* MOON */

.hero::before {
    content: "";
    position: absolute;
    width: 155px;
    height: 155px;
    border-radius: 50%;
    background: #d9d9d9;
    top: 65px;
    left: 36%;

    box-shadow:
        0 0 0 24px rgba(255,255,255,.07),
        0 0 0 48px rgba(255,255,255,.04);
}


/* SUN */

.hero::after {
    content: "";
    position: absolute;
    width: 150px;
    height: 150px;
    border-radius: 50%;
    background: #edff19;
    top: 95px;
    right: 9%;

    box-shadow: 0 0 45px rgba(255, 237, 85, .3);
}


/* DECORATIONS */

.night-stars {
    position: absolute;
    top: 30px;
    left: 7%;
    font-size: 18px;
    letter-spacing: 22px;
    color: white;
    z-index: 2;
}

.night-cloud {
    position: absolute;
    top: 100px;
    left: 10%;
    font-size: 38px;
    color: white;
    z-index: 2;
}

.day-cloud {
    position: absolute;
    top: 160px;
    right: 12%;
    font-size: 42px;
    z-index: 2;
}


/* OCEAN */

.hero-ocean {
    position: absolute;
    height: 100px;
    bottom: 0;
    left: 0;
    width: 100%;

    background:
        repeating-linear-gradient(
            170deg,
            #1260d9 0px,
            #1260d9 13px,
            #237ef2 14px,
            #237ef2 27px
        );

    clip-path: polygon(
        0 25%, 10% 15%, 20% 28%, 30% 12%,
        40% 26%, 50% 10%, 60% 25%,
        70% 13%, 80% 28%, 90% 12%,
        100% 25%, 100% 100%, 0 100%
    );

    z-index: 3;
}


/* HERO CONTENT */

.hero-content {
    position: absolute;
    z-index: 5;
    top: 35px;
    left: 35px;
    max-width: 450px;
    color: white;
}

.hero-label {
    display: inline-block;
    padding: 7px 13px;
    border: 1px solid rgba(255,255,255,.3);
    background: rgba(255,255,255,.12);
    border-radius: 30px;
    font-size: 11px;
    letter-spacing: 1px;
    font-weight: 800;
}

.hero-content h1 {
    color: white;
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px, 4vw, 47px);
    line-height: 1.08;
    margin-top: 20px;
    margin-bottom: 12px;
}

.hero-content p {
    color: #e0ecff;
    font-size: 14px;
    line-height: 1.7;
    max-width: 370px;
}


/* =====================================================
   SECTION
===================================================== */

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 23px;
    font-weight: 700;
    color: #102c52;
    margin-bottom: 5px;
}

.section-desc {
    font-size: 13px;
    color: #70839c;
    margin-bottom: 18px;
}


/* =====================================================
   CARDS
===================================================== */

.info-card {
    background: linear-gradient(135deg, #e4f1ff, #ffffff);
    border: 1px solid #d5e7fa;
    padding: 17px;
    border-radius: 16px;
    margin-top: 15px;
    color: #17345b;
}

.result-day {
    background: linear-gradient(135deg, #fff8d8, #ffffff);
    border: 1px solid #f1dc82;
    border-radius: 20px;
    padding: 25px;
}

.result-night {
    background: linear-gradient(135deg, #e7edff, #ffffff);
    border: 1px solid #c9d5ff;
    border-radius: 20px;
    padding: 25px;
}

.result-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 35px;
    font-weight: 700;
    color: #10213b;
}


/* =====================================================
   STREAMLIT BUTTON
===================================================== */

div.stButton > button {
    border: none;
    border-radius: 13px;
    min-height: 49px;

    background: linear-gradient(
        90deg,
        #1769e8,
        #3988ff
    );

    color: white;
    font-weight: 800;

    box-shadow: 0 7px 18px rgba(23,105,232,.2);
}

div.stButton > button:hover {
    color: white;
    border: none;
    transform: translateY(-2px);
}


/* =====================================================
   FILE UPLOADER
===================================================== */

[data-testid="stFileUploader"] {
    background: #f7faff;
    border: 1.5px dashed #8eb2e5;
    border-radius: 16px;
    padding: 12px;
}

/* TULISAN PILIH GAMBAR MENJADI HITAM */

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p {
    color: #000000 !important;
}

/* TOMBOL UPLOAD */

[data-testid="stFileUploaderDropzone"] button {
    background: #1769e8 !important;
    border: none !important;
    border-radius: 8px !important;
}

/* TULISAN TOMBOL UPLOAD MENJADI PUTIH */

[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button span,
[data-testid="stFileUploaderDropzone"] button p {
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* HOVER TOMBOL UPLOAD */

[data-testid="stFileUploaderDropzone"] button:hover {
    background: #0d55c5 !important;
    color: #ffffff !important;
}


/* IMAGE */

[data-testid="stImage"] img {
    border-radius: 16px;
}


/* =====================================================
   FOOTER
===================================================== */

.footer {
    text-align: center;
    color: #8292a8;
    font-size: 12px;
    padding-top: 35px;
}


/* =====================================================
   RESPONSIVE MOBILE
===================================================== */

@media(max-width: 700px) {

    .hero {
        height: 420px;
    }

    .hero-content {
        left: 20px;
        top: 25px;
        max-width: 85%;
    }

    .hero::before {
        width: 100px;
        height: 100px;
        top: 200px;
        left: 35%;
    }

    .hero::after {
        width: 105px;
        height: 105px;
        top: 220px;
        right: 8%;
    }

    .hero-ocean {
        height: 75px;
    }

    .result-title {
        font-size: 28px;
    }
}

/* METRIC TEXT COLOR - BLACK */

/* Judul metric */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #000000 !important;
}

/* Nilai metric */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #000000 !important;
}

/* Teks tambahan metric */
[data-testid="stMetricDelta"] {
    color: #000000 !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL AND SCALER
# =====================================================

@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_model_and_scaler():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "day_night_model.h5 tidak ditemukan."
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            "scaler.pkl tidak ditemukan."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image_bytes):

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Gambar tidak dapat dibaca."
        )

    image = cv2.resize(
        image,
        (256, 256)
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# =====================================================
# 5. HERO SECTION
# =====================================================

st.html("""
<div class="hero">

    <div class="night-stars">
        ✦ · ✧ · ✦ · ✧
    </div>

    <div class="night-cloud">
        ☁
    </div>

    <div class="day-cloud">
        ☁
    </div>

    <div class="hero-content">

        <span class="hero-label">
            MACHINE LEARNING PROJECT
        </span>

        <h1>
            Discover the<br>
            Day & Night
        </h1>

        <p>
            Kenali suasana siang dan malam melalui
            teknologi Image Classification.
            Unggah gambar dan biarkan AI melakukan analisis.
        </p>

    </div>

    <div class="hero-ocean"></div>

</div>
""")


# =====================================================
# 6. UPLOAD SECTION
# =====================================================

st.write("")

st.markdown(
    '<div class="section-title">🔍 Image Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-desc">Unggah gambar untuk memulai proses identifikasi siang atau malam.</div>',
    unsafe_allow_html=True
)

left, right = st.columns(
    [1, 1],
    gap="large"
)


# =====================================================
# 7. UPLOAD PANEL
# =====================================================

with left:

    with st.container(border=True):

        st.markdown("### 📤 Upload Image")

        uploaded_file = st.file_uploader(
            "Pilih gambar dari perangkat",
            type=["jpg", "jpeg", "png"],
            help="Format gambar yang didukung: JPG, JPEG, PNG."
        )

        st.caption(
            "Gunakan gambar dengan objek yang terlihat jelas."
        )

        classify_clicked = st.button(
            "✨ Analyze Image",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None
        )

    st.html("""
    <div class="info-card">

        <b>💡 Cara menggunakan aplikasi</b>

        <p style="
            font-size:13px;
            color:#61758e;
            margin-bottom:0;
            line-height:1.9;
        ">
            1. Pilih gambar dari perangkat.<br>
            2. Periksa preview gambar.<br>
            3. Klik Analyze Image.<br>
            4. Lihat hasil klasifikasi AI.
        </p>

    </div>
    """)


# =====================================================
# 8. IMAGE PREVIEW
# =====================================================

with right:

    st.markdown("### 🖼️ Image Preview")

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Gambar yang akan dianalisis",
            use_container_width=True
        )

    else:

        with st.container(border=True):

            st.html("""
            <div style="
                min-height:230px;
                display:flex;
                flex-direction:column;
                align-items:center;
                justify-content:center;
                text-align:center;
            ">

                <div style="font-size:55px;">
                    🌄
                </div>

                <div style="
                    font-size:17px;
                    font-weight:800;
                    color:#17345b;
                ">
                    No Image Selected
                </div>

                <div style="
                    font-size:13px;
                    color:#8292a8;
                    margin-top:8px;
                ">
                    Your image preview will appear here.
                </div>

            </div>
            """)


# =====================================================
# 9. PREDICTION SECTION
# =====================================================

if classify_clicked and uploaded_file is not None:

    try:

        with st.spinner(
            "AI sedang menganalisis gambar..."
        ):

            model, scaler = load_model_and_scaler()

            features = preprocess_image(
                uploaded_file.getvalue()
            )

            scaled_features = scaler.transform(
                features
            )

            prediction = model.predict(
                scaled_features,
                verbose=0
            )

            score = float(
                np.asarray(prediction).reshape(-1)[0]
            )

        if not np.isfinite(score) or not 0 <= score <= 1:

            raise ValueError(
                "Output model tidak valid."
            )

        is_day = score > 0.5

        if is_day:

            label = "DAY"
            emoji = "☀️"

            description = (
                "Gambar terdeteksi sebagai suasana siang hari."
            )

            result_class = "result-day"
            confidence = score

        else:

            label = "NIGHT"
            emoji = "🌙"

            description = (
                "Gambar terdeteksi sebagai suasana malam hari."
            )

            result_class = "result-night"
            confidence = 1 - score

        st.write("")

        st.markdown(
            "## 📊 Classification Result"
        )

        st.html(f"""
        <div class="{result_class}">

            <div style="
                font-size:12px;
                font-weight:800;
                letter-spacing:2px;
                color:#71829b;
            ">
                PREDICTION RESULT
            </div>

            <div class="result-title">
                {emoji} {label}
            </div>

            <div style="
                font-size:14px;
                color:#53657e;
            ">
                {description}
            </div>

        </div>
        """)

        col1, col2 = st.columns(2)

        col1.metric(
            "Confidence Score",
            f"{confidence * 100:.2f}%"
        )

        col2.metric(
            "Model Output",
            f"{score:.4f}"
        )

        st.progress(
            max(0.0, min(1.0, confidence))
        )

        st.caption(
            "Confidence score merupakan nilai turunan dari output sigmoid model, "
            "bukan jaminan akurasi prediksi."
        )

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat memproses gambar: {error}"
        )


# =====================================================
# 10. FOOTER
# =====================================================

st.html("""
<div class="footer">

    <b>DAY & NIGHT CLASSIFIER</b><br>

    Image Classification · HOG Feature Extraction · Deep Learning

    <br><br>

    © 2026 Machine Learning Project

</div>
""")

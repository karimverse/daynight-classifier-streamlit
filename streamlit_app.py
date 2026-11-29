
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pickle

from skimage.feature import hog
from pathlib import Path

# Konfigurasi halaman
st.set_page_config(
    page_title="Day & Night Classifier",
    page_icon="🌗",
    layout="centered"
)

MODEL_PATH = "day_night_model.h5"
SCALER_PATH = "scaler.pkl"


@st.cache_resource
def load_model_and_scaler():
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


def preprocess_image(image_bytes):
    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Gambar tidak dapat dibaca.")

    image = cv2.resize(image, (256, 256))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# Tampilan aplikasi
st.title("🌗 Day & Night Image Classifier")

st.write(
    "Unggah gambar untuk mengetahui apakah "
    "gambar tersebut menunjukkan kondisi siang atau malam."
)

uploaded_file = st.file_uploader(
    "Pilih gambar",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(
        uploaded_file,
        caption="Gambar yang diunggah",
        use_container_width=True
    )

    if st.button("🔍 Klasifikasikan Gambar", type="primary"):
        try:
            with st.spinner("Sedang menganalisis gambar..."):
                model, scaler = load_model_and_scaler()

                features = preprocess_image(
                    uploaded_file.getvalue()
                )

                data = scaler.transform(features)
                prediction = model.predict(data, verbose=0)

                score = float(np.asarray(prediction).reshape(-1)[0])

                if score > 0.5:
                    result = "DAY ☀️"
                else:
                    result = "NIGHT 🌙"

            st.success(f"Hasil Klasifikasi: {result}")

        except Exception as error:
            st.error(f"Terjadi kesalahan: {error}")
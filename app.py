from pathlib import Path
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "leaflens_model.keras"

IMAGE_SIZE = (224, 224)

CATEGORIES = [
    "Blight_Infected_Leaf",
    "Healthy_Leaf",
    "Powdery_Mildew_Leaf"
]

st.set_page_config(
    page_title="LeafLens",
    page_icon="🌿",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

st.title("🌿 LeafLens")
st.subheader("Leaf Disease Detection Under Changing Light")

st.write(
    "Upload a leaf image to check its predicted category."
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    if st.button("Predict Leaf Category"):

        with st.spinner("Analyzing image..."):

            model = load_model()

            resized_image = image.resize(IMAGE_SIZE)

            image_array = np.array(resized_image)
            image_array = image_array / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            prediction = model.predict(image_array)

            predicted_index = np.argmax(prediction[0])
            confidence = float(prediction[0][predicted_index]) * 100

            predicted_category = model.output_shape[-1]

            class_names = [
                "Blight_Infected_Leaf",
                "Healthy_Leaf",
                "Powdery_Mildew_Leaf"
            ]

            st.success("Prediction Completed!")

            st.write("### Predicted Category")
            st.write(class_names[predicted_index])

            st.write("### Model Confidence")
            st.write(f"{confidence:.2f}%")

            st.warning(
                "This is an experimental prediction. "
                "The model has a very small training dataset "
                "and may not identify diseases accurately."
            )
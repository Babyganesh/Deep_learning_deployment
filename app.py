
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="CNN Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# Application title
st.title("CNN - Handwritten Digit Recognition")
st.write("Upload a handwritten digit image to predict the number.")

# Model file path
MODEL_PATH = Path(__file__).parent / "mnist_cnn.keras"

# Load trained CNN model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )
    return model

# Model loading
try:
    model = load_model()
    st.success("CNN Model Loaded Successfully!")

except Exception as e:
    st.error("Model loading failed!")
    st.exception(e)
    st.stop()

# Upload image
uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    try:
        # Read image
        image = Image.open(uploaded_file).convert("L")

        st.image(
            image,
            caption="Uploaded Image",
            width=200
        )

        # Resize image to 28x28
        image = ImageOps.fit(image, (28, 28))

        # Convert image into array
        image_array = np.array(image)

        # Invert image for white background
        image_array = 255 - image_array

        # Normalize image
        image_array = image_array.astype("float32") / 255.0

        # Reshape image
        image_array = image_array.reshape(1, 28, 28, 1)

        # Prediction
        prediction = model.predict(
            image_array,
            verbose=0
        )

        # Get predicted digit
        predicted_digit = np.argmax(prediction[0])

        # Confidence score
        confidence = np.max(prediction[0]) * 100

        # Display output
        st.subheader("Prediction Result")

        st.success(f"Predicted Digit: {predicted_digit}")

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    except Exception as e:
        st.error("Image prediction failed!")
        st.exception(e)

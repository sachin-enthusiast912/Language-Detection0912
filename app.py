import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# --------------------------------
# PAGE SETTINGS
# --------------------------------
st.set_page_config(
    page_title="Language Classifier",
    page_icon="🧠",
    layout="centered"
)

# --------------------------------
# LOAD MODEL
# --------------------------------
@st.cache_resource
def load_my_model():
    model = load_model("model/mvp_model.h5")
    return model

model = load_my_model()

# --------------------------------
# GET MODEL INPUT SIZE
# --------------------------------
input_shape = model.input_shape

# Example:
# (None, 224, 224, 3)

height = input_shape[1]
width = input_shape[2]

# --------------------------------
# CLASS NAMES
# CHANGE THESE
# --------------------------------
class_names = [
    "Odia",
    "Tamil",
    "Marathi",
    "Bengali",
    "Manipuri",
    "Gujarati",
    "Hindi",
    "Urudu",
    "Punjabi",
    "Assamese",
    "Malayalam",
    "Telugu",
    "Kannada"
]

# --------------------------------
# TITLE
# --------------------------------
st.title("🧠 Language Detection App")

st.write("Upload an image for prediction.")

# --------------------------------
# IMAGE UPLOAD
# --------------------------------
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------
# PREDICTION
# --------------------------------
if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert("RGB")

    # Show uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # --------------------------------
    # RESIZE IMAGE
    # --------------------------------
    image = image.resize((width, height))

    # Convert image to numpy array
    img_array = np.array(image)

    # Normalize image
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Show final image shape
    st.write("Model Input Shape:", img_array.shape)

    # --------------------------------
    # MODEL PREDICTION
    # --------------------------------
    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[predicted_index]

    confidence = float(np.max(prediction)) * 100

    # --------------------------------
    # RESULTS
    # --------------------------------
    st.success(f"Prediction: {predicted_class}")

    st.info(f"Confidence: {confidence:.2f}%")

    # --------------------------------
    # SHOW ALL CLASS PROBABILITIES
    # --------------------------------
    st.subheader("Prediction Probabilities")

    for i, class_name in enumerate(class_names):

        prob = float(prediction[0][i]) * 100

        st.write(f"{class_name}: {prob:.2f}%")

        st.progress(int(prob))
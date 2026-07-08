import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Automated Quality Control",
    page_icon="🍎",
    layout="centered"
)

# --- 2. LOAD MODEL AND CLASSES ---
@st.cache_resource # Caches the model so it doesn't reload on every button click
def load_model():
    if os.path.exists('fruit_classifier_model.h5'):
        return tf.keras.models.load_model('fruit_classifier_model.h5')
    return None

@st.cache_data
def load_classes():
    if os.path.exists('classes.txt'):
        with open('classes.txt', 'r') as f:
            return [line.strip() for line in f.readlines()]
    return ["Apple", "Banana", "Orange"] # Fallback

model = load_model()
class_names = load_classes()

# --- 3. UI LAYOUT ---
st.title("🏭 Industrial Produce Sorter")
st.markdown("Upload an image of a fruit from the conveyor belt to classify it instantly.")

# Sidebar with project info (Great for LinkedIn context!)
with st.sidebar:
    st.header("About this Project")
    st.write("This application uses a Convolutional Neural Network (CNN) built with TensorFlow to classify images of fruits.")
    st.write("**Classes Supported:**")
    for name in class_names:
        st.write(f"- {name.capitalize()}")

# --- 4. IMAGE UPLOADER & PREDICTION ---
if model is None:
    st.error("⚠️ Model not found! Please run `train_model.py` first to generate the `.h5` model file.")
else:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_container_width=True)
        
        st.write("Processing...")
        
        # Preprocess the image to match our training data
        # Convert image to RGB (in case of PNG with transparency)
        image = image.convert('RGB')
        # Resize to 128x128
        image = image.resize((128, 128))
        img_array = tf.keras.utils.img_to_array(image)
        img_array = tf.expand_dims(img_array, 0) # Create a batch of 1
        
        # Make Prediction
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0]) # Get probabilities
        
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        # Display Results
        st.success(f"**Prediction:** {predicted_class.capitalize()}")
        
        # Progress bar for visual impact
        st.write(f"Confidence: {confidence:.2f}%")
        st.progress(int(confidence))
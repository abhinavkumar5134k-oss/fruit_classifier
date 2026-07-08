import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# --- 1. CONFIGURATION ---
# Define the size we want to resize all images to (e.g., 128x128 pixels)
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32

# Path to your dataset (We'll set this up in the next step!)
# Expected structure: dataset/apple/, dataset/banana/, dataset/orange/
DATA_DIR = "dataset/" 

def build_and_train_model():
    print("Loading dataset...")
    
    # --- 2. DATA LOADING & PREPROCESSING ---
    # Automatically loads images from folders, resizes them, and splits into Training data (80%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    # Loads the remaining 20% for Validation (testing the model's accuracy)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE
    )

    class_names = train_ds.class_names
    print(f"Classes found: {class_names}")

    # Optimize dataset performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # --- 3. MODEL ARCHITECTURE (The CNN) ---
    num_classes = len(class_names)

    model = models.Sequential([
        # Normalize pixel values from 0-255 to 0-1
        layers.Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        
        # 1st Convolutional Block (Extracts basic features like edges)
        layers.Conv2D(16, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        
        # 2nd Convolutional Block (Extracts complex features like shapes/textures)
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        
        # 3rd Convolutional Block
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(),
        
        # Flatten 2D matrices into a 1D array for the final decision making
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax') # Softmax outputs probabilities
    ])

    # --- 4. COMPILING & TRAINING ---
    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=['accuracy'])

    print("Starting training...")
    epochs = 10 # Number of times the model sees the entire dataset
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )

    # --- 5. SAVE THE MODEL ---
    model.save('fruit_classifier_model.h5')
    print("Model saved successfully as 'fruit_classifier_model.h5'")
    
    # Save the class names to a text file so our web app knows what they are
    with open('classes.txt', 'w') as f:
        f.write('\n'.join(class_names))

if __name__ == "__main__":
    # Ensure the dataset directory exists before running
    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory '{DATA_DIR}' not found.")
        print("Please create a folder named 'dataset' with subfolders for each fruit type.")
    else:
        build_and_train_model()
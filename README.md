🏭 Industrial Produce Sorter (CNN Image Classifier)

An automated quality control web application that uses a custom-trained Convolutional Neural Network (CNN) to classify images of fruits (Apples, Bananas, Oranges). Built as part of my internship at Codec Technologies.

🚀 Features

Custom Deep Learning Model: Built a CNN from scratch using TensorFlow/Keras to extract features and classify fruit images.

Interactive Dashboard: Deployed a user-friendly frontend using Streamlit for real-time image uploads and predictions.

Confidence Scoring: Outputs the model's confidence percentage using Softmax probability distribution.

🛠️ Tech Stack

Language: Python

Machine Learning: TensorFlow, Keras, NumPy

Frontend: Streamlit

Image Processing: Pillow (PIL)

📂 Project Structure

fruit_classifier/
├── dataset/                  # Training data (organized by class: /apple, /banana, /orange)
├── app.py                    # Streamlit web dashboard script
├── train_model.py            # CNN architecture and model training script
├── fruit_classifier_model.h5 # Saved trained model weights
├── classes.txt               # Auto-generated list of model classes
└── requirements.txt          # Python dependencies


⚙️ How to Run Locally

1. Clone the repository and navigate to the project folder:

git clone [https://github.com/yourusername/industrial-produce-sorter.git](https://github.com/yourusername/industrial-produce-sorter.git)
cd industrial-produce-sorter


2. Install Dependencies:

pip install -r requirements.txt


3. Train the Model:
(Note: Ensure you have populated the dataset/ folder with subfolders of images for each class before running).

python train_model.py


4. Launch the Web Dashboard:

streamlit run app.py


📸 Screenshots

(Add a screenshot of your Streamlit app running here by dragging and dropping an image into GitHub!)

Developed by [Your Name] - Codec Technologies Internship
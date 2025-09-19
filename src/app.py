import os
import cv2
import numpy as np
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from sklearn.svm import SVC
import pickle

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'  
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

IMG_SIZE = 64

# Load your pretrained SVM model from disk or train inside here
model_path = "src/svm_model.pkl"

try:
    with open(model_path, 'rb') as f:
        clf = pickle.load(f)
    print("Loaded SVM model!")
except Exception as e:
    print(f"Error loading model: {e}")
    clf = None
    print("No trained model found. Train model and save svm_model.pkl")

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img_gray.flatten().reshape(1, -1)

@app.route("/", methods=["GET", "POST"])
def upload_and_predict():
    if request.method == "POST":
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Preprocess and predict
            features = preprocess_image(filepath)
            pred_label = clf.predict(features)[0] if clf else -1

            label = "Cat" if pred_label == 0 else "Dog" if pred_label == 1 else "No prediction"
            return render_template("result.html", label=label, filename=filename)
    return render_template("upload.html")

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename), code=301)

if __name__ == "__main__":
    app.run(debug=True)


# Dog vs Cat Image Classifier (SVM + Flask Web App)

A simple and interactive web application to classify uploaded images as **Dog** or **Cat** using a Support Vector Machine (SVM) model trained on the [Kaggle Dogs vs Cats dataset](https://www.kaggle.com/c/dogs-vs-cats/data).

---

## 🖼️ Project Overview

This project demonstrates:
- Training a classical machine learning SVM on image data for basic image classification.
- Image preprocessing using OpenCV and scikit-learn.
- A modern, mobile-friendly web interface with Flask + Bootstrap for live image upload and prediction.

---

## 🚀 Demo

- Upload a photo of a dog or cat.
- Get an immediate prediction via the web UI.
- Displays the uploaded image and the predicted class (“Dog” or “Cat”).

---

## 📁 Project Structure

cats-dogs-svm/
├── data/ # Kaggle image files (not included)
│ ├── train/ # Training images
│ └── test1/ # Test images (optional)
├── outputs/ # SVM results CSV
├── src/
│ ├── app.py # Flask app
│ ├── svm_image_classifier.py # Model training and export
│ └── templates/
│   ├── upload.html # Upload form page
│   └── result.html # Results page
├── uploads/ # User-uploaded images (runtime)
├── requirements.txt
├── gitignore
└── README.md

---

## 🛠️ How to Run

1. **Download the dataset**  
   Get [Dogs vs Cats | Kaggle](https://www.kaggle.com/c/dogs-vs-cats/data) and extract sample images to `data/train/`.

2. **Install dependencies**
    ```
    pip install -r requirements.txt
    ```

3. **Train and save the SVM model**
    ```
    python src/svm_image_classifier.py
    ```
   This creates `src/svm_model.pkl` (the trained SVM) and a results CSV.

4. **Launch the Flask web app**
    ```
    python src/app.py
    ```
   Go to `http://127.0.0.1:5000/` in your browser.

---

## ⚙️ Technologies Used

- Python, Flask for the web server
- scikit-learn for SVM modeling
- OpenCV for image preprocessing
- Bootstrap 5 for attractive frontend styling

---

## ✅ Features

- Upload (drag-and-drop or file select) any .jpg image of a dog or cat.
- Image automatically resized and processed for SVM prediction.
- Modern responsive interface (Bootstrap).
- Prediction result and photo preview.
- Easily extensible for new ML models.

---

## 🔍 Notes

- For quick testing, you can use a subset of 500–2000 images from the Kaggle set.
- Basic image preprocessing: grayscale, resize, flatten for SVM.
- Accuracy is modest compared to deep learning but demonstrates classical ML on image tasks.

---

## 🙋‍♂️ Author

CHIRAG O (github.com/Chirag-O2004)

---

## 📜 References

- [Kaggle Dogs vs Cats Competition](https://www.kaggle.com/c/dogs-vs-cats/data)
- [scikit-learn: SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)
- [Flask Official Docs](https://flask.palletsprojects.com/)
- [Bootstrap 5](https://getbootstrap.com/)

---

*This project is for educational/demo purposes. For high-accuracy image classification, use CNN models or transfer learning with Keras/PyTorch/TensorFlow.*

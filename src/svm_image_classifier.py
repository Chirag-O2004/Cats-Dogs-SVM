import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Set directories; adjust as needed
DATA_DIR = 'data/train'
IMG_SIZE = 64  # resize images to 64x64 for speed

def load_images(data_dir, img_size):
    X, y = [], []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        label = 0 if 'cat' in fname else 1  # cat=0, dog=1
        img = cv2.imread(fpath)
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            X.append(img_gray.flatten())
            y.append(label)
    return np.array(X), np.array(y)

X, y = load_images(DATA_DIR, IMG_SIZE)
print("Loaded images:", X.shape)

# For large datasets, use a random subset for quick training/testing
if X.shape[0] > 2000:
    X, _, y, _ = train_test_split(X, y, train_size=2000, stratify=y, random_state=42)

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train SVM classifier
clf = SVC(kernel='linear', C=1.0)
clf.fit(X_train, y_train)
import pickle

# Save the trained model
with open('src/svm_model.pkl', 'wb') as f:
    pickle.dump(clf, f)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"SVM Test Accuracy: {acc:.3f}")

# Optionally, save predictions & report
import pandas as pd
results = pd.DataFrame({"true": y_test, "pred": y_pred})
results.to_csv("outputs/svm_results.csv", index=False)


import os
import cv2
import numpy as np

from tensorflow.keras.models import load_model, Model

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# ==============================
# SETTINGS
# ==============================

IMG_SIZE = 48

DATASET_PATH = "F:/FER_Project/data/archive/train"

MODEL_PATH = "F:/FER_Project/autoencoder/models/autoencoder.keras"

# ==============================
# LOAD AUTOENCODER
# ==============================

autoencoder = load_model(MODEL_PATH)

# ==============================
# EXTRACT ENCODER
# ==============================

encoder = Model(
    inputs=autoencoder.input,
    outputs=autoencoder.layers[4].output
)

encoder.summary()

# ==============================
# LOAD DATASET
# ==============================

data = []
labels = []

emotion_map = {}

print("Loading dataset...")

for idx, emotion in enumerate(os.listdir(DATASET_PATH)):

    emotion_path = os.path.join(DATASET_PATH, emotion)

    if not os.path.isdir(emotion_path):
        continue

    emotion_map[idx] = emotion

    for img_name in os.listdir(emotion_path):

        img_path = os.path.join(emotion_path, img_name)

        img = cv2.imread(
            img_path,
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            continue

        img = cv2.resize(
            img,
            (IMG_SIZE, IMG_SIZE)
        )

        img = img.astype("float32") / 255.0

        data.append(img)

        labels.append(idx)

data = np.array(data)
labels = np.array(labels)

# reshape
data = np.reshape(
    data,
    (-1, IMG_SIZE, IMG_SIZE, 1)
)

print("Dataset shape:", data.shape)

# ==============================
# EXTRACT LATENT FEATURES
# ==============================

print("Extracting latent features...")

features = encoder.predict(data)

print("Feature shape before flatten:", features.shape)

# flatten features
features = features.reshape(features.shape[0], -1)

print("Flattened feature shape:", features.shape)

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    features,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# ==============================
# SVM CLASSIFIER
# ==============================

print("Training SVM classifier...")

svm = SVC(
    kernel='rbf',
    C=10,
    gamma='scale'
)

svm.fit(X_train, y_train)

# ==============================
# PREDICTION
# ==============================

y_pred = svm.predict(X_test)

# ==============================
# EVALUATION
# ==============================

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(f"AE + SVM Accuracy: {accuracy*100:.2f}%")
print("================================\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=[
        emotion_map[i]
        for i in sorted(emotion_map.keys())
    ]
))
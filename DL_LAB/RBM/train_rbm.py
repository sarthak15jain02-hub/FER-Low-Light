import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import BernoulliRBM
from sklearn.preprocessing import MinMaxScaler

# ==============================
# SETTINGS
# ==============================

IMG_SIZE = 48

DATASET_PATH = "F:/FER_Project/data/archive/train"

# ==============================
# LOAD IMAGES
# ==============================

data = []

print("Loading images...")

for emotion in os.listdir(DATASET_PATH):

    emotion_path = os.path.join(DATASET_PATH, emotion)

    if not os.path.isdir(emotion_path):
        continue

    for img_name in os.listdir(emotion_path):

        img_path = os.path.join(emotion_path, img_name)

        img = cv2.imread(img_path,
                         cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img,
                         (IMG_SIZE, IMG_SIZE))

        img = img.astype("float32") / 255.0

        data.append(img)

data = np.array(data)

print("Dataset shape:", data.shape)

# ==============================
# FLATTEN IMAGES
# ==============================

X = data.reshape((data.shape[0], -1))

print("Flattened shape:", X.shape)

# ==============================
# NORMALIZATION
# ==============================

scaler = MinMaxScaler()

X = scaler.fit_transform(X)

# ==============================
# RBM MODEL
# ==============================

rbm = BernoulliRBM(
    n_components=256,
    learning_rate=0.01,
    batch_size=32,
    n_iter=10,
    verbose=True,
    random_state=42
)

print("Training RBM...")

rbm.fit(X)

print("RBM training completed!")

# ==============================
# TRANSFORM FEATURES
# ==============================

features = rbm.transform(X[:10])

print("Feature shape:", features.shape)

# ==============================
# RECONSTRUCTION
# ==============================

reconstructed = np.dot(
    features,
    rbm.components_
)

reconstructed = reconstructed.reshape(
    (-1, IMG_SIZE, IMG_SIZE)
)

# ==============================
# DISPLAY RESULTS
# ==============================

plt.figure(figsize=(20,4))

for i in range(10):

    # original
    ax = plt.subplot(2,10,i+1)

    plt.imshow(data[i],
               cmap='gray')

    plt.axis("off")

    # reconstructed
    ax = plt.subplot(2,10,i+11)

    plt.imshow(reconstructed[i],
               cmap='gray')

    plt.axis("off")

plt.show()
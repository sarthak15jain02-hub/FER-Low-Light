import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D
from tensorflow.keras.layers import UpSampling2D
from tensorflow.keras.optimizers import Adam

# ==============================
# SETTINGS
# ==============================

IMG_SIZE = 48

DATASET_PATH = "F:/FER_Project/data/archive/train"

MODEL_PATH = "F:/FER_Project/autoencoder/models/autoencoder.keras"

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

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        img = img.astype("float32") / 255.0

        data.append(img)

data = np.array(data)

# reshape for CNN
data = np.reshape(data, (-1, IMG_SIZE, IMG_SIZE, 1))

print("Dataset shape:", data.shape)

# ==============================
# AUTOENCODER MODEL
# ==============================

input_img = Input(shape=(IMG_SIZE, IMG_SIZE, 1))

# ==============================
# ENCODER
# ==============================

x = Conv2D(32, (3,3), activation='relu', padding='same')(input_img)
x = MaxPooling2D((2,2), padding='same')(x)

x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
encoded = MaxPooling2D((2,2), padding='same')(x)

# ==============================
# DECODER
# ==============================

x = Conv2D(64, (3,3), activation='relu', padding='same')(encoded)
x = UpSampling2D((2,2))(x)

x = Conv2D(32, (3,3), activation='relu', padding='same')(x)
x = UpSampling2D((2,2))(x)

decoded = Conv2D(1, (3,3),
                 activation='sigmoid',
                 padding='same')(x)

# ==============================
# BUILD MODEL
# ==============================

autoencoder = Model(input_img, decoded)

autoencoder.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy'
)

autoencoder.summary()

# ==============================
# TRAIN
# ==============================

history = autoencoder.fit(
    data,
    data,
    epochs=10,
    batch_size=32,
    shuffle=True,
    validation_split=0.2
)

# ==============================
# SAVE MODEL
# ==============================

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

autoencoder.save(MODEL_PATH)

print("Model saved!")

# ==============================
# SHOW RECONSTRUCTIONS
# ==============================

decoded_imgs = autoencoder.predict(data[:10])

plt.figure(figsize=(20,4))

for i in range(10):

    # original
    ax = plt.subplot(2,10,i+1)
    plt.imshow(data[i].reshape(IMG_SIZE,IMG_SIZE),
               cmap='gray')
    plt.axis("off")

    # reconstructed
    ax = plt.subplot(2,10,i+11)
    plt.imshow(decoded_imgs[i].reshape(IMG_SIZE,IMG_SIZE),
               cmap='gray')
    plt.axis("off")

plt.show()
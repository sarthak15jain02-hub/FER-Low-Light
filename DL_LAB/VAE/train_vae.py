import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.models import Model

# ==============================
# SETTINGS
# ==============================

IMG_SIZE = 48
LATENT_DIM = 16

DATASET_PATH = "F:/FER_Project/data/archive/train"

MODEL_PATH = "F:/FER_Project/vae/vae_model.keras"

# ==============================
# LOAD DATA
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

data = np.reshape(data, (-1, IMG_SIZE, IMG_SIZE, 1))

print("Dataset shape:", data.shape)

# ==============================
# SAMPLING LAYER
# ==============================

class Sampling(layers.Layer):

    def call(self, inputs):

        z_mean, z_log_var = inputs

        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]

        epsilon = tf.random.normal(shape=(batch, dim))

        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# ==============================
# ENCODER
# ==============================

encoder_inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

x = layers.Conv2D(32, 3,
                  activation="relu",
                  strides=2,
                  padding="same")(encoder_inputs)

x = layers.Conv2D(64, 3,
                  activation="relu",
                  strides=2,
                  padding="same")(x)

x = layers.Flatten()(x)

x = layers.Dense(128, activation="relu")(x)

z_mean = layers.Dense(LATENT_DIM,
                      name="z_mean")(x)

z_log_var = layers.Dense(LATENT_DIM,
                         name="z_log_var")(x)

z = Sampling()([z_mean, z_log_var])

encoder = Model(
    encoder_inputs,
    [z_mean, z_log_var, z],
    name="encoder"
)

encoder.summary()

# ==============================
# DECODER
# ==============================

latent_inputs = layers.Input(shape=(LATENT_DIM,))

x = layers.Dense(12 * 12 * 64,
                 activation="relu")(latent_inputs)

x = layers.Reshape((12, 12, 64))(x)

x = layers.Conv2DTranspose(
    64,
    3,
    strides=2,
    activation="relu",
    padding="same"
)(x)

x = layers.Conv2DTranspose(
    32,
    3,
    strides=2,
    activation="relu",
    padding="same"
)(x)

decoder_outputs = layers.Conv2D(
    1,
    3,
    activation="sigmoid",
    padding="same"
)(x)

decoder = Model(
    latent_inputs,
    decoder_outputs,
    name="decoder"
)

decoder.summary()

# ==============================
# VAE MODEL
# ==============================

class VAE(Model):

    def __init__(self, encoder, decoder, **kwargs):

        super().__init__(**kwargs)

        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):

        with tf.GradientTape() as tape:

            z_mean, z_log_var, z = self.encoder(data)

            reconstruction = self.decoder(z)

            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    tf.keras.losses.binary_crossentropy(
                        data,
                        reconstruction
                    ),
                    axis=(1,2)
                )
            )

            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + z_log_var
                    - tf.square(z_mean)
                    - tf.exp(z_log_var),
                    axis=1
                )
            )

            total_loss = reconstruction_loss + kl_loss

        grads = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        self.optimizer.apply_gradients(
            zip(grads, self.trainable_weights)
        )

        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss
        }

vae = VAE(encoder, decoder)

vae.compile(
    optimizer=tf.keras.optimizers.Adam()
)

# ==============================
# TRAIN
# ==============================

vae.fit(
    data,
    epochs=10,
    batch_size=32
)



# ==============================
# SAVE ENCODER & DECODER
# ==============================

encoder.save("F:/FER_Project/VAE/models/encoder.keras")

decoder.save("F:/FER_Project/VAE/models/decoder.keras")

print("Encoder and Decoder saved!")

print("VAE saved!")

# ==============================
# TEST RECONSTRUCTION
# ==============================

z_mean, z_log_var, z = encoder.predict(data[:10])

reconstructed = decoder.predict(z)

plt.figure(figsize=(20,4))

for i in range(10):

    # original
    ax = plt.subplot(2,10,i+1)

    plt.imshow(
        data[i].reshape(IMG_SIZE, IMG_SIZE),
        cmap='gray'
    )

    plt.axis("off")

    # reconstructed
    ax = plt.subplot(2,10,i+11)

    plt.imshow(
        reconstructed[i].reshape(IMG_SIZE, IMG_SIZE),
        cmap='gray'
    )

    plt.axis("off")

plt.show()
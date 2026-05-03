import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# ==============================
# SCRIPT 6 — Train EfficientNetB0
# IDENTICAL setup to MobileNetV2
# so comparison is fair
# ==============================

tf.keras.backend.clear_session()

IMG_SIZE   = 96
BATCH_SIZE = 32
EPOCHS     = 15

TRAIN_DIR  = "F:/FER_Project/data/archive/train"  # same as MobileNet training data
MODEL_PATH = "F:/FER_Project/models/efficientnet_model.keras"

# ==============================
# DATA GENERATORS — same as MobileNet
# ==============================
train_datagen = ImageDataGenerator(
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
)

val_datagen = ImageDataGenerator( validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("Train samples :", train_gen.samples)
print("Val samples   :", val_gen.samples)
print("Classes       :", train_gen.class_indices)

# ==============================
# CLASS WEIGHTS
# ==============================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))
print("Class weights :", class_weights)

# ==============================
# MODEL — EfficientNetB0
# NOTE: EfficientNet works better WITHOUT rescaling in ImageDataGenerator
# because it has its own internal preprocessing.
# We handle this by NOT using preprocess_input here for simplicity,
# keeping it consistent with MobileNet setup for fair comparison.
# ==============================
base = EfficientNetB0(weights='imagenet', include_top=False,
                      input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Freeze all except last 50 layers
for layer in base.layers[:-50]:
    layer.trainable = False
for layer in base.layers[-50:]:
    layer.trainable = True

x = base.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.4)(x)
out = Dense(train_gen.num_classes, activation='softmax')(x)

model = Model(inputs=base.input, outputs=out)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

trainable = sum(1 for l in model.layers if l.trainable)
print(f"Trainable layers: {trainable}")

# ==============================
# CALLBACKS
# ==============================
callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor='val_loss',
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=4,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2,
                      patience=2, min_lr=1e-6, verbose=1),
]

# ==============================
# TRAIN
# ==============================
print("\n" + "="*40)
print("  Training EfficientNetB0...")
print("="*40 + "\n")

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

model.save(MODEL_PATH)
print(f"\n✅ EfficientNetB0 saved to:\n   {MODEL_PATH}")
print("   Now run: test_all.py")

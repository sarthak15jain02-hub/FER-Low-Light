import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

# 🔥 LOAD MODEL
model = load_model("F:/FER_Project/models/final_model.keras")

# 🔥 CHANGE THIS PATH FOR DIFFERENT TESTS
#test_dir = "F:/FER_Project/data/archive/test"
#test_dir = "F:/FER_Project/data/low_light_test"
test_dir = "F:/FER_Project/data/combined_test"

IMG_SIZE = 96

data = []
labels = []

# 🔥 SORTED (VERY IMPORTANT FIX)
emotions = sorted(os.listdir(test_dir))
label_map = {emotion: i for i, emotion in enumerate(emotions)}

print("Classes:", label_map)

# LOAD IMAGES
for emotion in emotions:
    folder = os.path.join(test_dir, emotion)

    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        data.append(img)
        labels.append(label_map[emotion])

data = np.array(data)
labels = np.array(labels)

# 🔥 FIX SHAPE ISSUE
labels = to_categorical(labels, num_classes=7)

# 🔥 EVALUATE
loss, accuracy = model.evaluate(data, labels)

print("\n✅ Test Accuracy:", accuracy)

# 🔥 PREDICTIONS
y_pred = model.predict(data)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(labels, axis=1)

print("\n📊 Classification Report:\n")
print(classification_report(y_true, y_pred_classes))

print("\n📉 Confusion Matrix:\n")
print(confusion_matrix(y_true, y_pred_classes))
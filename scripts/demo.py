import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("F:/FER_Project/models/final_model.keras")

IMG_SIZE = 96

# Emotion labels (7 classes)
emotion_map = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprise"
}

# Convert to 5-class display
display_map = {
    "Angry": "Angry",
    "Disgust": "Neutral",
    "Fear": "Neutral",
    "Happy": "Happy",
    "Neutral": "Neutral",
    "Sad": "Sad",
    "Surprise": "Surprise"
}

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = face / 255.0

        face = np.reshape(face, (1, IMG_SIZE, IMG_SIZE, 3))

        preds = model.predict(face, verbose=0)
        class_idx = np.argmax(preds)

        emotion = emotion_map[class_idx]
        display_emotion = display_map[emotion]

        # Draw box
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

        # Show emotion
        cv2.putText(frame, display_emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
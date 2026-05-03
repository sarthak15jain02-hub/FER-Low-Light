import os
import cv2
import numpy as np
import csv
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# FIXED test_all.py
# Uses correct preprocess_input
# per model — this was the core bug
# ==============================

IMG_SIZE    = 96
NUM_CLASSES = 7
RESULTS_DIR = "F:/FER_Project/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = {
    "MobileNetV2"   : ("F:/FER_Project/models/mobilenet_model.keras",    "mobilenet"),
    "EfficientNetB0": ("F:/FER_Project/models/efficientnet_model.keras",  "efficientnet"),
}

TEST_SETS = {
    "Bright (1.5x)" : "F:/FER_Project/data/brightness_test/bright",
    "Normal (1.0x)" : "F:/FER_Project/data/brightness_test/normal",
    "Mild (0.5x)"   : "F:/FER_Project/data/brightness_test/mild",
    "Dark (0.3x)"   : "F:/FER_Project/data/brightness_test/dark",
    "Very Dark(0.2)": "F:/FER_Project/data/brightness_test/vdark",
    "CLAHE Enhanced": "F:/FER_Project/data/clahe_test",
}

def load_images(test_dir, preprocess_fn):
    emotions = sorted(os.listdir(test_dir))
    label_map = {e: i for i, e in enumerate(emotions)}
    data, labels = [], []
    for emotion in emotions:
        folder = os.path.join(test_dir, emotion)
        if not os.path.isdir(folder):
            continue
        for img_name in os.listdir(folder):
            img = cv2.imread(os.path.join(folder, img_name))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32")
            img = preprocess_fn(img)        # ← correct per-model preprocessing
            data.append(img)
            labels.append(label_map[emotion])
    return np.array(data), to_categorical(np.array(labels), NUM_CLASSES), emotions

summary_rows = []

print("=" * 60)
print("  EVALUATION — ALL MODELS × ALL TEST CONDITIONS")
print("=" * 60)

for model_name, (model_path, model_type) in MODELS.items():

    if not os.path.exists(model_path):
        print(f"\n⚠️  Not found: {model_path} — skipping.")
        continue

    # Pick correct preprocessing function
if model_type == "mobilenet":
    preprocess_fn = lambda x: x / 255.0   # old model used rescale
elif model_type == "efficientnet":
    preprocess_fn = eff_preprocess
    print(f"\n{'='*60}")
    print(f"  MODEL: {model_name}")
    print(f"{'='*60}")

    model = load_model(model_path)

    for test_label, test_dir in TEST_SETS.items():

        if not os.path.exists(test_dir):
            print(f"\n  ⚠️  Not found: {test_dir} — skipping.")
            continue

        print(f"\n  📂 {test_label}")

        data, labels, emotions = load_images(test_dir, preprocess_fn)

        if len(data) == 0:
            print("     No images — skipping.")
            continue

        loss, accuracy = model.evaluate(data, labels, verbose=0)
        accuracy_pct = round(accuracy * 100, 2)

        y_pred = np.argmax(model.predict(data, verbose=0), axis=1)
        y_true = np.argmax(labels, axis=1)

        report = classification_report(y_true, y_pred,
                                       target_names=emotions,
                                       output_dict=True)
        cm = confusion_matrix(y_true, y_pred)

        print(f"     Accuracy : {accuracy_pct}%")
        print(f"     Loss     : {round(loss, 4)}")
        print(classification_report(y_true, y_pred, target_names=emotions))
        print(f"     Confusion Matrix:\n{cm}\n")

        # Save text report
        fname = f"{model_name.replace(' ','_')}_{test_label.split()[0]}.txt"
        with open(os.path.join(RESULTS_DIR, fname), "w") as f:
            f.write(f"Model    : {model_name}\n")
            f.write(f"Test Set : {test_label}\n")
            f.write(f"Accuracy : {accuracy_pct}%\n")
            f.write(f"Loss     : {round(loss,4)}\n\n")
            f.write(classification_report(y_true, y_pred, target_names=emotions))
            f.write(f"\nConfusion Matrix:\n{cm}\n")

        macro = report.get("macro avg", {})
        summary_rows.append({
            "Model"    : model_name,
            "TestSet"  : test_label,
            "Accuracy" : f"{accuracy_pct}%",
            "Precision": round(macro.get("precision", 0), 3),
            "Recall"   : round(macro.get("recall", 0), 3),
            "F1"       : round(macro.get("f1-score", 0), 3),
        })

# Save CSV
csv_path = os.path.join(RESULTS_DIR, "summary_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f,
        fieldnames=["Model","TestSet","Accuracy","Precision","Recall","F1"])
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
print(f"  {'Model':<18} {'Test Condition':<20} {'Accuracy':>10} {'F1':>8}")
print(f"  {'-'*58}")
for row in summary_rows:
    print(f"  {row['Model']:<18} {row['TestSet']:<20} "
          f"{row['Accuracy']:>10} {row['F1']:>8}")

print(f"\n✅ Results saved to: {RESULTS_DIR}")
import os
import cv2

# ==============================
# SCRIPT 4 — CLAHE Enhancement
# Enhances the "dark" test images
# using CLAHE on LAB color space
# Run AFTER Script 3
# ==============================

INPUT  = "F:/FER_Project/data/brightness_test/dark"   # dark test images (gamma=0.3)
OUTPUT = "F:/FER_Project/data/clahe_test"             # CLAHE enhanced output

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

os.makedirs(OUTPUT, exist_ok=True)

print("=" * 45)
print("Applying CLAHE enhancement on dark test images")
print("=" * 45 + "\n")

for emotion in sorted(os.listdir(INPUT)):
    in_path  = os.path.join(INPUT, emotion)
    out_path = os.path.join(OUTPUT, emotion)
    if not os.path.isdir(in_path):
        continue
    os.makedirs(out_path, exist_ok=True)
    count = 0
    for img_name in os.listdir(in_path):
        img = cv2.imread(os.path.join(in_path, img_name))
        if img is None:
            continue
        # Convert BGR → LAB
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        # Apply CLAHE only on L channel (brightness)
        cl = clahe.apply(l)
        # Merge and convert back
        enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)
        cv2.imwrite(os.path.join(out_path, img_name), enhanced)
        count += 1
    print(f"  {emotion:<12}: {count} enhanced images")

print(f"\n✅ CLAHE test set created at:\n   {OUTPUT}")

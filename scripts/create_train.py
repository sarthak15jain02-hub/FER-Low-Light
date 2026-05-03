import os
import cv2
import shutil

# ==============================
# SCRIPT 2 — Create Training Dataset
# Creates 5 brightness versions and
# combines them into one training folder
# ==============================

INPUT  = "F:/FER_Project/data/archive/train"
TEMP   = "F:/FER_Project/data/brightness_versions/train"
OUTPUT = "F:/FER_Project/data/multi_light_train"

# 5 brightness levels using gamma scaling
# gamma > 1 = brighter, gamma < 1 = darker
LEVELS = {
    "bright": 1.5,   # harsh/over-exposed light
    "normal": 1.0,   # original image
    "mild"  : 0.5,   # dim indoor
    "dark"  : 0.3,   # low-light room
    "vdark" : 0.2,   # near night / very dark
}

def apply_gamma(img, gamma):
    out = img.astype("float32") * gamma
    out = out.clip(0, 255).astype("uint8")
    return out

def create_level(input_dir, out_dir, gamma):
    os.makedirs(out_dir, exist_ok=True)
    for emotion in sorted(os.listdir(input_dir)):
        in_path  = os.path.join(input_dir, emotion)
        out_path = os.path.join(out_dir, emotion)
        if not os.path.isdir(in_path):
            continue
        os.makedirs(out_path, exist_ok=True)
        count = 0
        for img_name in os.listdir(in_path):
            img = cv2.imread(os.path.join(in_path, img_name))
            if img is None:
                continue
            cv2.imwrite(os.path.join(out_path, img_name), apply_gamma(img, gamma))
            count += 1
        print(f"    {emotion:<12}: {count} images")

def combine_levels():
    os.makedirs(OUTPUT, exist_ok=True)
    emotions = sorted(os.listdir(os.path.join(TEMP, "normal")))
    for emotion in emotions:
        dest = os.path.join(OUTPUT, emotion)
        os.makedirs(dest, exist_ok=True)
        for level_name in LEVELS:
            src_path = os.path.join(TEMP, level_name, emotion)
            if not os.path.exists(src_path):
                continue
            for img_name in os.listdir(src_path):
                src  = os.path.join(src_path, img_name)
                dst  = os.path.join(dest, f"{level_name}_{img_name}")
                shutil.copy(src, dst)
        total = len(os.listdir(dest))
        print(f"  {emotion:<12}: {total} total images (5x)")

# ==============================
print("=" * 45)
print("STEP 1: Generating brightness levels...")
print("=" * 45)
for name, gamma in LEVELS.items():
    print(f"\n  [{name.upper()}] gamma = {gamma}")
    create_level(INPUT, os.path.join(TEMP, name), gamma)

print("\n" + "=" * 45)
print("STEP 2: Combining into one training folder...")
print("=" * 45 + "\n")
combine_levels()

print(f"\n✅ Done. Training data at:\n   {OUTPUT}")
print(f"   Dataset is 5x larger than original.")

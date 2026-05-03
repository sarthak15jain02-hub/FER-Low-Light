import os
import cv2

# ==============================
# SCRIPT 3 — Create Test Datasets
# Creates one SEPARATE test folder
# per brightness level for evaluation
# ===========
INPUT     = "F:/FER_Project/data/archive/test"
TEST_BASE = "F:/FER_Project/data/brightness_test"

LEVELS = {
    "bright": 1.5,
    "normal": 1.0,
    "mild"  : 0.5,
    "dark"  : 0.3,
    "vdark" : 0.2,
}

def apply_gamma(img, gamma):
    out = img.astype("float32") * gamma
    out = out.clip(0, 255).astype("uint8")
    return out

def create_test_level(input_dir, out_dir, gamma):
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

# ==============================
print("=" * 45)
print("Creating separate test sets per brightness level")
print("=" * 45)

for name, gamma in LEVELS.items():
    out_dir = os.path.join(TEST_BASE, name)
    print(f"\n  [{name.upper()}] gamma={gamma}")
    create_test_level(INPUT, out_dir, gamma)

print(f"\n✅ Done. Test folders created under:\n   {TEST_BASE}")
print("   Folders: bright / normal / mild / dark / vdark")

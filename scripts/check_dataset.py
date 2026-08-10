import os

# ==============================
# CHANGE THESE PATHS AS NEEDED
# ==============================
PATHS_TO_CHECK = [
    "F:/FER_Project/data/archive/train",
    "F:/FER_Project/data/archive/test",
  #  "F:/FER_Project/data/multi_light_train",   # new combined
#    "F:/FER_Project/data/multi_light_test",    # new combined test
]

def check_dataset(path):
    if not os.path.exists(path):
        print(f"  ❌ NOT FOUND: {path}\n")
        return

    emotions = sorted(os.listdir(path))
    total = 0

    print(f"  📁 {path}")
    print(f"  {'Emotion':<15} {'Count':>8}")
    print(f"  {'-'*25}")

    for emotion in emotions:
        folder = os.path.join(path, emotion)
        if not os.path.isdir(folder):
            continue
        count = len([f for f in os.listdir(folder)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        total += count
        print(f"  {emotion:<15} {count:>8}")

    print(f"  {'TOTAL':<15} {total:>8}")
    print(f"  Classes found: {len(emotions)}\n")

print("=" * 45)
print("  DATASET CHECKER")
print("=" * 45 + "\n")

for p in PATHS_TO_CHECK:
    check_dataset(p)

print("✅ Done. Check counts above before training.")
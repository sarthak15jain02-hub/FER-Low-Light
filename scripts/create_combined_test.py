import os
import shutil

normal_dir = "F:/FER_Project/data/archive/test"
low_dir = "F:/FER_Project/data/low_light_test"
combined_dir = "F:/FER_Project/data/combined_test"

os.makedirs(combined_dir, exist_ok=True)

for emotion in os.listdir(normal_dir):

    normal_path = os.path.join(normal_dir, emotion)
    low_path = os.path.join(low_dir, emotion)
    combined_path = os.path.join(combined_dir, emotion)

    os.makedirs(combined_path, exist_ok=True)

    # Copy NORMAL images
    for img in os.listdir(normal_path):
        shutil.copy(os.path.join(normal_path, img),
                    os.path.join(combined_path, "n_" + img))

    # Copy LOW-LIGHT images
    for img in os.listdir(low_path):
        shutil.copy(os.path.join(low_path, img),
                    os.path.join(combined_path, "l_" + img))

print("✅ Combined TEST dataset created")
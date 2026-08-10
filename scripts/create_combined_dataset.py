import os
import shutil

# INPUT PATHS
normal_train = "F:/FER_Project/data/archive/train"
low_light_train = "F:/FER_Project/data/low_light_train"

combined_train = "F:/FER_Project/data/combined_train"

os.makedirs(combined_train, exist_ok=True)

print("Creating combined dataset...\n")

for emotion in os.listdir(normal_train):

    normal_path = os.path.join(normal_train, emotion)
    low_path = os.path.join(low_light_train, emotion)

    combined_path = os.path.join(combined_train, emotion)

    os.makedirs(combined_path, exist_ok=True)

    # COPY NORMAL IMAGES
    for img in os.listdir(normal_path):
        src = os.path.join(normal_path, img)
        dst = os.path.join(combined_path, "normal_" + img)
        shutil.copy(src, dst)

    # COPY LOW LIGHT IMAGES
    for img in os.listdir(low_path):
        src = os.path.join(low_path, img)
        dst = os.path.join(combined_path, "low_" + img)
        shutil.copy(src, dst)

print("✅ Combined dataset created successfully!")
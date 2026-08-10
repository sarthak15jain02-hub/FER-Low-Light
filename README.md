# Facial Emotion Recognition Under Low-Light Conditions

### Illumination-aware Facial Emotion Recognition using MobileNetV2, with EfficientNetB0 benchmarking and representation-learning experiments

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)](https://opencv.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white)](https://keras.io/)
[![Status](https://img.shields.io/badge/Status-Active%20Research%20Project-blue)]()

> **MTech Research Project — VJTI Mumbai**  
> **Author:** Sarthak Jain | **Guide:** Dr. S. S. Lachure

## Overview

This project investigates **Facial Emotion Recognition (FER) under varying illumination conditions**. The primary system uses **MobileNetV2 transfer learning** for seven-class emotion classification and evaluates how performance changes from normal lighting to increasingly dark and bright conditions.

The repository also contains controlled illumination experiments, CLAHE preprocessing experiments, detailed classification reports and confusion matrices, an EfficientNetB0 benchmark, a real-time OpenCV demo, and independent Autoencoder, Variational Autoencoder (VAE), and Restricted Boltzmann Machine (RBM) implementations.

The central engineering question is:

> **How robust is a lightweight facial emotion classifier when illumination conditions change?**

## Key Highlights

- MobileNetV2 is the primary FER classifier.
- ImageNet transfer learning is used for efficient feature extraction.
- Testing covers **Very Dark, Dark, Mild, Normal, and Bright** conditions.
- Additional **CLAHE-enhanced** evaluation is included.
- EfficientNetB0 is implemented as a comparative experiment.
- Evaluation includes accuracy, precision, recall, F1-score, and confusion matrices.
- A real-time webcam inference pipeline is implemented with OpenCV and TensorFlow/Keras.
- Autoencoder, VAE, and RBM are implemented as independent representation-learning experiments.
- Large datasets and trained model binaries are excluded from Git tracking.

## Emotion Classes

| Emotion |
|---|
| Angry |
| Disgust |
| Fear |
| Happy |
| Neutral |
| Sad |
| Surprise |

# 1. System Architecture

### Main classification pipeline

```text
FER Dataset
    ↓
Preprocessing + Augmentation
    ↓
MobileNetV2 Backbone
(ImageNet pretrained)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(128, ReLU)
    ↓
Dropout(0.4)
    ↓
Dense(7, Softmax)
    ↓
Emotion Prediction
```

### Illumination evaluation

```text
Test Images
    ├── Normal
    ├── Bright
    ├── Mild
    ├── Dark
    ├── Very Dark
    └── CLAHE Enhanced
             ↓
       Model Evaluation
             ↓
 Accuracy + Precision + Recall + F1 + Confusion Matrix
```

### Real-time pipeline

```text
Webcam Frame
    ↓
Face Detection
    ↓
Face Crop
    ↓
Resize + Normalize
    ↓
MobileNetV2
    ↓
Emotion + Confidence
```

# 2. Dataset & Illumination Strategy

The project uses the **FER2013** facial emotion recognition dataset and its seven standard emotion categories.

Controlled brightness transformations are used to study robustness:

| Condition | Intensity | Interpretation |
|---|---:|---|
| Very Dark | 0.2× | Severe low-light |
| Dark | 0.3× | Dim environment |
| Mild | 0.5× | Reduced illumination |
| Normal | 1.0× | Original condition |
| Bright | 1.5× | High illumination |
| CLAHE | — | Contrast-enhanced preprocessing |

This creates a controlled test environment in which the same recognition system can be evaluated under different visual conditions.

# 3. Primary Model — MobileNetV2

MobileNetV2 is the main classification backbone because it provides a useful balance between computational efficiency and feature-extraction capability.

The model uses **ImageNet pretrained weights** with the original ImageNet classifier removed. A custom FER classification head is attached.

Important training components include:

| Component | Configuration |
|---|---|
| Backbone | MobileNetV2 |
| Pretraining | ImageNet |
| Optimizer | Adam |
| Learning rate | `1e-4` in the primary configuration |
| Loss | Categorical Crossentropy |
| Output | 7-class Softmax |
| Augmentation | Rotation, shifts, zoom, shear, horizontal flip, brightness |
| Class balancing | `compute_class_weight` |
| Regularization | Dropout |
| Callbacks | ModelCheckpoint, EarlyStopping, ReduceLROnPlateau |

Selected deeper MobileNetV2 layers are fine-tuned while earlier pretrained feature-extraction layers are frozen.

# 4. MobileNetV2 Results

Current repository results:

| Test Condition | Accuracy |
|---|---:|
| Normal | **49.64%** |
| Bright | **48.17%** |
| Mild | **46.97%** |
| Dark | **44.59%** |
| Very Dark | **39.78%** |
| CLAHE Enhanced | **38.82%** |

The Normal-to-Very-Dark difference is approximately **9.86 percentage points**, showing that severe illumination remains a major challenge.

CLAHE did not improve the current results; the observed CLAHE accuracy was **38.82%**. This is retained as an experimental finding rather than being hidden.

# 5. EfficientNetB0 Benchmark

The repository also contains an EfficientNetB0 experiment:

| Test Condition | Accuracy |
|---|---:|
| Normal | 28.26% |
| Bright | 30.52% |
| Mild | 38.11% |
| Dark | 41.76% |
| Very Dark | 46.86% |
| CLAHE Enhanced | 34.25% |

These results are treated as an experimental benchmark. The project does not assume that a larger or newer architecture automatically performs better; the measured results are retained for comparison and analysis.

# 6. Evaluation

The `results/` directory contains detailed outputs for the experiments, including:

- Accuracy
- Loss
- Precision
- Recall
- F1-score
- Per-class metrics
- Confusion matrices

This enables analysis beyond overall accuracy and helps identify which emotions are most affected by illumination changes.

# 7. Real-Time Demo

The main demo is:

```text
scripts/demo.py
```

It uses OpenCV for webcam capture and face detection and TensorFlow/Keras for model inference.

Runtime flow:

```text
Camera
  ↓
Frame Capture
  ↓
Face Detection
  ↓
Face Crop
  ↓
Resize
  ↓
Normalization
  ↓
Model Prediction
  ↓
Emotion + Confidence
```

The existing demo can be extended with probability bars, prediction smoothing, FPS, emotion history, multi-face support, and screenshot/video capture without changing the trained model.

# 8. Additional Deep Learning Experiments

## Autoencoder

Located under:

```text
DL_LAB/AE/
```

The Autoencoder learns a compressed representation and reconstructs the input:

```text
Input → Encoder → Latent Representation → Decoder → Reconstruction
```

Purpose: unsupervised representation learning and reconstruction analysis.

## Variational Autoencoder

Located under:

```text
DL_LAB/VAE/
```

The VAE learns a probabilistic latent space using mean and variance, samples a latent vector using the reparameterization trick, and reconstructs the image.

Its loss combines:

```text
Total Loss = Reconstruction Loss + KL Divergence
```

Purpose: probabilistic representation learning and generative modelling.

## Restricted Boltzmann Machine

Located under:

```text
DL_LAB/RBM/
```

The RBM learns hidden representations using visible and hidden units and Contrastive Divergence.

```text
Image → Flatten → Visible Units ↔ Hidden Units → Reconstruction
```

These three models are **independent experiments** and are not currently part of the MobileNetV2 classification pipeline.

# 9. Repository Structure

```text
FER-Low-Light/
│
├── DL_LAB/
│   ├── AE/
│   │   ├── ae_sum_classifier.py
│   │   └── train_autoencoder.py
│   ├── RBM/
│   │   └── train_rbm.py
│   └── VAE/
│       └── train_vae.py
│
├── ieee/
│   └── IEEEtran.cls
│
├── results/
│   ├── MobileNetV2_*.txt
│   ├── EfficientNetB0_*.txt
│   ├── *_report.txt
│   └── summary_results.csv
│
├── scripts/
│   ├── check_dataset.py
│   ├── create_clahe_test.py
│   ├── create_combined_dataset.py
│   ├── create_combined_test.py
│   ├── create_test.py
│   ├── create_train.py
│   ├── demo.py
│   ├── generate_figures.py
│   ├── test_all.py
│   ├── test_model.py
│   ├── train_efficientnet.py
│   ├── train_mobilenet.py
│   └── train_model.py
│
├── fer_ieee.pdf
├── fer_study_guide.html
├── requirements.txt
└── .gitignore
```

Datasets and trained model binaries are intentionally excluded through `.gitignore`.

# 10. Reproducibility

Clone:

```bash
git clone git@github.com:sarthak15jain02-hub/FER-Low-Light.git
cd FER-Low-Light
```

Create environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The dataset must be supplied separately and placed in the locations expected by the scripts.

# 11. Limitations

- Low-light performance is still substantially below normal-light performance.
- Synthetic brightness transformations cannot fully reproduce real camera behaviour, sensor noise, shadows, color shifts, or motion blur.
- The current classifier is not intended to represent state-of-the-art FER accuracy.
- Some emotion classes are substantially harder to classify than others.
- CLAHE did not improve the current evaluation.
- Autoencoder, VAE, and RBM are currently standalone experiments rather than downstream classifiers.

# 12. Future Work

Potential extensions include:

- Real low-light FER data collection.
- Illumination-aware preprocessing/enhancement.
- Attention mechanisms.
- Vision Transformer experiments.
- Better class balancing and augmentation.
- Latent-feature classification using AE/VAE representations.
- Temporal prediction smoothing for video.
- Multi-face emotion recognition.
- Web/mobile deployment.
- Model compression and edge inference.

# 13. Research Artifacts

The repository contains:

- [`fer_ieee.pdf`](./fer_ieee.pdf) — research paper/documentation.
- [`fer_study_guide.html`](./fer_study_guide.html) — project study and viva reference.
- `results/` — experimental evaluation outputs.
- `scripts/` — training, testing, preprocessing, and demo scripts.

# 14. Why This Project Is Interesting

The project does not treat FER as only a seven-class classification problem. It evaluates how a trained vision system behaves when the visual environment changes.

The core idea is:

```text
Train FER Model
      ↓
Change Illumination
      ↓
Measure Performance
      ↓
Analyze Failure Modes
      ↓
Identify Robustness Limitations
      ↓
Develop Better Methods
```

This makes the repository useful as both an end-to-end computer-vision implementation and a foundation for further research into illumination-robust facial emotion recognition.

## Author

**Sarthak Jain**  
MTech Computer Engineering — VJTI Mumbai

## Repository

[FER-Low-Light](https://github.com/sarthak15jain02-hub/FER-Low-Light)

## License

This repository is primarily intended for academic and research use. Add an explicit open-source license before redistributing the project as a general-purpose software package.

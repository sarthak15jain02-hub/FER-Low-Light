# Facial Emotion Recognition Under Low-Light Conditions

**MTech Research Project — VJTI Mumbai**
**Author:** Sarthak Jain | **Guide:** Dr. S. S. Lachure

## Overview
A MobileNetV2-based FER system trained on 5 brightness levels
to achieve illumination-robust emotion recognition.

## Emotion Classes
Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise

## Brightness Levels Tested
| Level | Gamma | Condition |
|-------|-------|-----------|
| Very Dark | 0.2 | Near night |
| Dark | 0.3 | Dim indoor |
| Mild | 0.5 | Low ambient |
| Normal | 1.0 | Original |
| Bright | 1.5 | Overexposed |

## Key Results
| Condition | Accuracy |
|-----------|----------|
| Normal | 49.64% |
| Bright | 48.17% |
| Mild | 46.97% |
| Dark | 44.59% |
| Very Dark | 39.78% |
| CLAHE Enhanced | 38.82% |

## Project Structure
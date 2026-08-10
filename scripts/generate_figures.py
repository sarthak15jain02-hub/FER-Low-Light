import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import os

# Save location — change if needed
SAVE_DIR = "F:/FER_Project/results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ─────────────────────────────────────
# FIGURE 1 — Accuracy vs Brightness
# ─────────────────────────────────────
labels   = ['Very Dark\n(γ=0.2)', 'Dark\n(γ=0.3)', 'Mild\n(γ=0.5)',
            'Normal\n(γ=1.0)', 'Bright\n(γ=1.5)']
accuracy = [39.78, 44.59, 46.97, 49.64, 48.17]
clahe_x  = 1   # CLAHE is on Dark (γ=0.3) position
clahe_y  = 38.82

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(labels, accuracy, marker='o', linewidth=2.5,
        markersize=9, color='#1a3a8f', label='MobileNetV2')
ax.scatter(labels[clahe_x], clahe_y, marker='D', s=120,
           color='#e8420a', zorder=5, label='CLAHE Enhanced (γ=0.3)')

# Annotate each point
for i, (x, y) in enumerate(zip(labels, accuracy)):
    ax.annotate(f'{y}%', (x, y),
                textcoords="offset points", xytext=(0, 10),
                ha='center', fontsize=10, fontweight='bold', color='#1a3a8f')

ax.annotate(f'{clahe_y}%', (labels[clahe_x], clahe_y),
            textcoords="offset points", xytext=(28, -4),
            ha='center', fontsize=10, fontweight='bold', color='#e8420a')

ax.set_xlabel('Illumination Level', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('FER Accuracy Across Illumination Levels — MobileNetV2',
             fontsize=13, fontweight='bold')
ax.set_ylim(30, 58)
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_axisbelow(True)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "fig1_accuracy_curve.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("Figure 1 saved.")

# ─────────────────────────────────────
# FIGURE 2 — Per-Class F1 Bar Chart
# (replaces sample images which need real data)
# ─────────────────────────────────────
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

f1_normal = [0.54, 0.35, 0.33, 0.70, 0.43, 0.35, 0.66]
f1_dark   = [0.50, 0.32, 0.29, 0.54, 0.39, 0.32, 0.65]
f1_vdark  = [0.44, 0.30, 0.28, 0.39, 0.37, 0.31, 0.64]

x     = np.arange(len(emotions))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5))

b1 = ax.bar(x - width, f1_normal, width, label='Normal (γ=1.0)',
            color='#1a3a8f', alpha=0.9)
b2 = ax.bar(x,          f1_dark,   width, label='Dark (γ=0.3)',
            color='#c8922a', alpha=0.9)
b3 = ax.bar(x + width,  f1_vdark,  width, label='Very Dark (γ=0.2)',
            color='#e8420a', alpha=0.9)

ax.set_xlabel('Emotion Class', fontsize=12)
ax.set_ylabel('F1-Score', fontsize=12)
ax.set_title('Per-Class F1-Score Across Illumination Conditions',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(emotions, fontsize=10)
ax.set_ylim(0, 0.85)
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_axisbelow(True)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "fig2_perclass_f1.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("Figure 2 saved.")

# ─────────────────────────────────────
# FIGURE 3 — Confusion Matrix (Normal)
# ─────────────────────────────────────
cm = np.array([
    [1456,  38, 160, 106, 659, 259, 150],
    [ 148, 251,  30,  45,  83, 499,  57],
    [ 274,   9, 524,  29, 320, 384, 242],
    [ 186,  18, 103,1339, 245, 119,  94],
    [ 146,  10,  88,  94, 951, 188, 118],
    [ 262,   3, 215,  47, 452, 663,  56],
    [ 110,   2, 292,  45,  86,  26,1220],
])

# Normalize row-wise so colors show proportion not raw count
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

emotions_short = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm_norm, annot=cm, fmt='d',
            xticklabels=emotions_short,
            yticklabels=emotions_short,
            cmap='Blues', linewidths=0.5,
            ax=ax, annot_kws={"size": 8})

ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
ax.set_title('Confusion Matrix — Normal Illumination (γ=1.0)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "fig3_confusion_matrix.png"),
            dpi=300, bbox_inches='tight')
plt.close()
print("Figure 3 saved.")

print("\n✅ All 3 figures saved to:", SAVE_DIR)
print("   fig1_accuracy_curve.png")
print("   fig2_perclass_f1.png")
print("   fig3_confusion_matrix.png")
print("\nNow upload these 3 PNG files to Overleaf.")

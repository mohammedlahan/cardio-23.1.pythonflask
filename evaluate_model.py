"""
CardioPredict — Model Evaluation Script (Fixed)
Loads ALL images from each class folder to ensure complete evaluation.
Generates: Confusion Matrix, Accuracy, Precision, Recall, F1 Score
"""
import os, sys, json
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, ConfusionMatrixDisplay
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_DIR  = r"c:\Users\moham\OneDrive\Desktop\cardio (3)\cardio-23.1.pythonflask\main dataset\dataset"
MODEL_PATH   = r"c:\Users\moham\OneDrive\Desktop\cardio (3)\cardio-23.1.pythonflask\cardio_model.h5"
CLASS_NAMES_PATH = r"c:\Users\moham\OneDrive\Desktop\cardio (3)\cardio-23.1.pythonflask\class_names.json"
IMG_SIZE     = (224, 224)

# ── LOAD CLASS NAMES ─────────────────────────────────────────────────────────
with open(CLASS_NAMES_PATH, 'r') as f:
    CLASS_NAMES = json.load(f)
print(f"Classes: {CLASS_NAMES}\n")

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
print("Loading trained model...")
model = load_model(MODEL_PATH)
print(f"Model loaded successfully. Input shape: {model.input_shape}\n")

# ── MANUALLY LOAD ALL IMAGES ACROSS ALL CLASSES ───────────────────────────────
from PIL import Image as PILImage

print("Loading all images from dataset...\n")
all_images = []
all_labels = []
class_counts = {}

for class_idx, class_name in enumerate(CLASS_NAMES):
    folder = os.path.join(DATASET_DIR, class_name)
    if not os.path.isdir(folder):
        print(f"  [WARNING] Folder not found: {folder}")
        continue

    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    class_counts[class_name] = len(files)
    print(f"  Loading {class_name}: {len(files)} images...")

    for fname in files:
        fpath = os.path.join(folder, fname)
        try:
            img = PILImage.open(fpath).convert('RGB').resize(IMG_SIZE)
            img_array = np.array(img, dtype=np.float32)
            all_images.append(img_array)
            all_labels.append(class_idx)
        except Exception as e:
            pass  # skip corrupt files

print(f"\nTotal images loaded: {len(all_images)}")

# ── PREDICT IN BATCHES ────────────────────────────────────────────────────────
BATCH_SIZE = 64
all_images_np = np.array(all_images, dtype=np.float32)
all_labels_np = np.array(all_labels)

print(f"\nRunning predictions on {len(all_images_np)} images...\n")
y_pred_probs = model.predict(all_images_np, batch_size=BATCH_SIZE, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = all_labels_np

# ── PRINT METRICS ─────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  CARDIOPREDICT -- MODEL EVALUATION RESULTS (ALL CLASSES)")
print("="*65)

overall_acc = accuracy_score(y_true, y_pred) * 100
print(f"\n  Overall Accuracy: {overall_acc:.2f}%")

print("\n  Per-Class Report:")
print("-"*65)
report = classification_report(
    y_true, y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)
print(report)

# ── CONFUSION MATRIX ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)

print("  Confusion Matrix:")
print("-"*65)
header = f"{'':22}" + "".join(f"{name[:8]:>10}" for name in CLASS_NAMES)
print(f"  {header}")
for i, name in enumerate(CLASS_NAMES):
    row = f"  {name[:22]:22}" + "".join(f"{cm[i][j]:>10}" for j in range(len(CLASS_NAMES)))
    print(row)
print("="*65)

# ── CLASS DISTRIBUTION ────────────────────────────────────────────────────────
print("\n  Per-Class Accuracy:")
for i, name in enumerate(CLASS_NAMES):
    count = class_counts.get(name, 0)
    correct = cm[i][i]
    pct = (correct / count * 100) if count > 0 else 0
    print(f"   {name:22} : {count:5d} images | {correct:5d} correct | {pct:.1f}%")

print("\n"+"="*65)
print("  Interpretation:")
print("   - Diagonal = Correctly classified  [CORRECT]")
print("   - Off-diagonal = Misclassified     [WRONG]")
print("="*65)

# ── SAVE CONFUSION MATRIX CHART ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
disp.plot(ax=ax, cmap='Blues', colorbar=True)
ax.set_title(f'CardioPredict -- Confusion Matrix\nOverall Accuracy: {overall_acc:.2f}%',
             fontsize=14, fontweight='bold', pad=15)
plt.xticks(rotation=30, ha='right', fontsize=9)
plt.tight_layout()
output_path = r"c:\Users\moham\OneDrive\Desktop\cardio (3)\cardio-23.1.pythonflask\confusion_matrix.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n  Confusion matrix chart saved to:\n  {output_path}")
print("\nEvaluation complete.")

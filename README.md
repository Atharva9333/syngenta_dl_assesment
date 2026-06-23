# Multi-Crop Pest & Disease Classification

**Deep Learning Assessment -- Agricultural Image Classification Pipeline**

A hierarchical deep learning pipeline for classifying crop diseases and pest infestations across three crops (Cotton, Tomato, Rice) with nine condition classes, built with PyTorch and EfficientNet-B0.

---

## Problem Statement

Given ~188 field-captured images of three crop types, the objective is to build an image classification system that:
1. Identifies the crop type (Cotton, Tomato, or Rice)
2. Diagnoses the specific condition (Healthy, or a pest/disease category)

### Dataset Breakdown

| Crop | Condition | Images | Visual Indicators |
|------|-----------|--------|-------------------|
| Cotton | Aphids | 33 | Insect clusters, white shed skins on leaf surface |
| Cotton | Healthy | 23 | Clean lobed leaves, no visible damage |
| Cotton | Jassids | 20 | Leaf curling, yellowing margins |
| Tomato | Healthy | 16 | Compound serrated leaves, no damage |
| Tomato | Thrips / TLCV | 11 | Leaf curl, stunted growth |
| Tomato | Whitefly | 22 | Tiny white insects, powdery coating |
| Rice | Healthy | 21 | Green paddy plants |
| Rice | Yellow Stem Borer | 13 | Yellowing, wilting stems |
| Rice | Brown Spot | 29 | Brown lesions, leaf discoloration |

**Total: 188 images across 9 classes (3 crops x 3 conditions)**

---

## Data Quality Audit

Before modeling, an automated quality audit was performed on all images to identify issues that could compromise model training.

### Issues Found
- **Hands in images** -- Farmers holding leaves for the camera. Without removal, the model could learn "hand present = pest" as a spurious shortcut, which is a data leakage risk.
- **Dark images** -- Several images (especially Rice) taken in poor field lighting conditions.
- **Quality variance** -- Mix of blurry, low-resolution, and high-quality captures from different phone cameras.
- **Stock photo watermarks** -- Some Rice Healthy images had Adobe Stock watermarks.

---

## Data Cleaning Pipeline

Two main cleaning operations were applied to all images:

### 1. Hand/Skin Removal via Inpainting

HSV-based skin detection (H:[0-25], S:[30-170], V:[60-255]) identifies skin-colored pixels. When skin coverage exceeds 5%, morphological operations clean the mask, and OpenCV Telea inpainting fills the region with surrounding texture.

**Before vs After -- Cotton Aphids:**

<p align="center">
  <img src="results/comparisons/cotton_aphids_comparison.jpg" width="600"/>
</p>

**Before vs After -- Tomato Whitefly:**

<p align="center">
  <img src="results/comparisons/tomato_whitefly_comparison.jpg" width="600"/>
</p>

**Before vs After -- Rice Brown Spot:**

<p align="center">
  <img src="results/comparisons/rice_brownspot_comparison.jpg" width="600"/>
</p>

### 2. Contrast Enhancement (CLAHE)

For dark field images, CLAHE (Contrast Limited Adaptive Histogram Equalization) was applied on the L channel of LAB color space with clip limit 2.0 and 8x8 tile grid.

---

## Model Architecture

### Hierarchical Two-Stage Design

Instead of a flat 9-class classifier, a two-stage hierarchical pipeline was built:

```
Image --> [Stage 1: Crop ID] --> [Stage 2: Pest Classifier for that crop]
              |                         |
        Cotton/Tomato/Rice      Aphids/Healthy/Jassids (Cotton)
                                Healthy/Thrips/Whitefly (Tomato)
                                Healthy/StemBorer/BrownSpot (Rice)
```

**Why hierarchical?**
- Crop identification is a visually simpler task than fine-grained pest diagnosis
- Each Stage 2 model only needs to distinguish 3 classes within one crop type
- Mirrors the real-world agronomist workflow: identify the plant first, then diagnose
- Extensible -- adding a new crop only requires training one new Stage 2 model

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Backbone | EfficientNet-B0 (ImageNet pretrained) |
| Input Size | 224 x 224 |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | CosineAnnealingLR |
| Epochs | 15 (early stopping, patience=7) |
| Batch Size | 16 |
| Loss | CrossEntropy with inverse-frequency class weights |
| Progressive Unfreezing | Backbone unfrozen at epoch 5 with 0.1x LR |

### Class Imbalance Handling
- Inverse-frequency class weights in the loss function
- WeightedRandomSampler in the dataloader for balanced batches

---

## Augmentation Strategy

Augmentations were chosen carefully to preserve pest-identifying visual features:

- **Color jitter**: Kept very mild (brightness/contrast +/-10%, hue +/-2%) since pests are identified partly by color
- **Blur**: Minimal Gaussian blur, applied only 10% of the time -- fine details matter for pest detection
- **Geometric**: More aggressive (flips, 30-degree rotations, random crops down to 70%) since spatial orientation is less important
- **CoarseDropout**: Random rectangular patches at 15% probability as regularization

---

## Results

### Training Curves

**Crop Identifier:**

<p align="center">
  <img src="results/crop_training_curves.png" width="800"/>
</p>

**Cotton Pest Classifier:**

<p align="center">
  <img src="results/pest_cotton_training_curves.png" width="800"/>
</p>

**Tomato Pest Classifier:**

<p align="center">
  <img src="results/pest_tomato_training_curves.png" width="800"/>
</p>

**Rice Pest Classifier:**

<p align="center">
  <img src="results/pest_rice_training_curves.png" width="800"/>
</p>

### Confusion Matrices

**Crop Identifier** (100% recall on Cotton, 70% on Rice, 28.6% on Tomato):

<p align="center">
  <img src="results/crop_confusion_matrix.png" width="800"/>
</p>

**Cotton Pest Classifier:**

<p align="center">
  <img src="results/pest_cotton_confusion_matrix.png" width="800"/>
</p>

**Tomato Pest Classifier:**

<p align="center">
  <img src="results/pest_tomato_confusion_matrix.png" width="800"/>
</p>

**Rice Pest Classifier:**

<p align="center">
  <img src="results/pest_rice_confusion_matrix.png" width="800"/>
</p>

### Classification Reports

```
Crop Identifier:    72.4% accuracy | Macro F1: 0.66
Cotton Pest:        41.7% accuracy | Macro F1: 0.29
Tomato Pest:        42.9% accuracy | Macro F1: 0.30
Rice Pest:          20.0% accuracy | Macro F1: 0.18
```

> **Note on accuracy:** With only 188 total images split across 9 classes, the test sets are extremely small (7-12 images each). The model performance is limited by dataset size, not architecture. The value of this project lies in the pipeline design, preprocessing methodology, and explainability approach rather than raw accuracy numbers.

---

## Model Explainability -- Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) was used to verify which image regions contribute to predictions. This confirms whether the model is focusing on actual pest features vs. background noise or artifacts.

**Crop Identifier Grad-CAM:**

<p align="center">
  <img src="results/gradcam_examples/crop_gradcam_examples.png" width="700"/>
</p>

**Cotton Pest Grad-CAM:**

<p align="center">
  <img src="results/gradcam_examples/pest_cotton_gradcam_examples.png" width="700"/>
</p>

**Tomato Pest Grad-CAM:**

<p align="center">
  <img src="results/gradcam_examples/pest_tomato_gradcam_examples.png" width="700"/>
</p>

**Rice Pest Grad-CAM:**

<p align="center">
  <img src="results/gradcam_examples/pest_rice_gradcam_examples.png" width="700"/>
</p>

---

## Project Structure

```
DL_Assessment/
    src/
        config.py            # Paths, hyperparameters, class mappings
        data_cleaning.py     # Quality audit + cleaning pipeline
        dataset.py           # PyTorch Dataset, augmentation, dataloaders
        model.py             # EfficientNet-B0 architecture
        train.py             # Training with progressive unfreezing
        evaluate.py          # Metrics, confusion matrices, Grad-CAM
    notebooks/
        01_EDA_and_Data_Audit.ipynb
        02_Preprocessing_Pipeline.ipynb
        03_Model_Training.ipynb
        04_Evaluation_and_GradCAM.ipynb
    data/
        cleaned/             # Preprocessed images
        splits/              # Train/val/test CSV files
        quality_report.csv   # Documented quality issues per image
    models/                  # Saved model checkpoints (.pth)
    results/                 # Training curves, confusion matrices, Grad-CAM
    requirements.txt
    run_pipeline.ps1         # One-command pipeline execution
```

---

## How to Run

### Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### Run the Notebooks (recommended)
Execute in order:
1. `notebooks/01_EDA_and_Data_Audit.ipynb` -- Data exploration & quality audit
2. `notebooks/02_Preprocessing_Pipeline.ipynb` -- Cleaning with before/after visuals
3. `notebooks/03_Model_Training.ipynb` -- Train both classifier approaches
4. `notebooks/04_Evaluation_and_GradCAM.ipynb` -- Metrics & explainability

### Or via Command Line
```bash
python -m src.data_cleaning          # Run preprocessing
python -m src.train hierarchical     # Train hierarchical models
python -m src.evaluate crop          # Evaluate crop classifier
python -m src.evaluate pest_cotton   # Evaluate cotton pest classifier
python -m src.evaluate pest_tomato   # Evaluate tomato pest classifier
python -m src.evaluate pest_rice     # Evaluate rice pest classifier
```

### One-Command Pipeline (Windows PowerShell)
```powershell
.\run_pipeline.ps1
```

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Framework | PyTorch |
| Backbone | EfficientNet-B0 (via timm) |
| Augmentation | Albumentations |
| Image Processing | OpenCV |
| Explainability | Grad-CAM |
| Visualization | Matplotlib, Seaborn |

---

## Limitations and Future Work

- **Dataset size**: 188 images is very small for deep learning. Performance is fundamentally constrained by data availability.
- **Skin detection**: The HSV-based approach works for most skin tones but is not perfect. A semantic segmentation model would be more robust.
- **Visual similarity**: Some pest classes (e.g., early aphid vs. jassid damage on cotton) are inherently difficult to distinguish with limited data.

**Potential improvements with more data:**
- Test-time augmentation (TTA) for higher inference confidence
- Knowledge distillation from larger EfficientNet variants
- Confidence thresholds to flag uncertain predictions for manual review
- Minimum 200-300 images per class for reliable pest-specific classification

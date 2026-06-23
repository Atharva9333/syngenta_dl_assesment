"""
Central configuration for the DL Assessment project.
All paths, hyperparameters, and constants in one place.
"""
import os
from pathlib import Path

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
GRADCAM_DIR = RESULTS_DIR / "gradcam_examples"

# Original dataset folders
DATASET_ROOT = PROJECT_ROOT  # The Dummy_Crp* folders are at project root

# ============================================================
# DATASET STRUCTURE — Mapping folder names to human-readable labels
# ============================================================
CROP_MAPPING = {
    "Dummy_Crp1": "Cotton",
    "Dummy_Crp2": "Tomato",
    "Dummy_Crp3": "Rice",
}

# Sub-folder → (Crop, Condition) mapping
CLASS_MAPPING = {
    # Cotton
    "C1A": {"crop": "Cotton", "condition": "Aphids",       "label_idx": 0},
    "C1H": {"crop": "Cotton", "condition": "Healthy",      "label_idx": 1},
    "C1J": {"crop": "Cotton", "condition": "Jassids",      "label_idx": 2},
    # Tomato
    "C2H": {"crop": "Tomato", "condition": "Healthy",      "label_idx": 3},
    "C2T": {"crop": "Tomato", "condition": "Thrips",       "label_idx": 4},
    "C2W": {"crop": "Tomato", "condition": "Whitefly",     "label_idx": 5},
    # Rice
    "C3H": {"crop": "Rice",   "condition": "Healthy",      "label_idx": 6},
    "C3Y": {"crop": "Rice",   "condition": "YellowStemBorer", "label_idx": 7},
    "C3b": {"crop": "Rice",   "condition": "BrownSpot",    "label_idx": 8},
}

# Crop-level labels for Stage 1 classifier
CROP_LABELS = {"Cotton": 0, "Tomato": 1, "Rice": 2}

# Per-crop condition labels for Stage 2 classifiers
COTTON_LABELS = {"Aphids": 0, "Healthy": 1, "Jassids": 2}
TOMATO_LABELS = {"Healthy": 0, "Thrips": 1, "Whitefly": 2}
RICE_LABELS   = {"Healthy": 0, "YellowStemBorer": 1, "BrownSpot": 2}

# Full 9-class label names (in order of label_idx)
CLASS_NAMES = [
    "Cotton_Aphids", "Cotton_Healthy", "Cotton_Jassids",
    "Tomato_Healthy", "Tomato_Thrips", "Tomato_Whitefly",
    "Rice_Healthy", "Rice_YellowStemBorer", "Rice_BrownSpot",
]

CROP_CLASS_NAMES = ["Cotton", "Tomato", "Rice"]

# ============================================================
# IMAGE PROCESSING
# ============================================================
IMG_SIZE = 224              # Input size for EfficientNet
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".tiff"}

# Quality gate thresholds
BLUR_THRESHOLD = 50.0       # Laplacian variance below this = too blurry
BRIGHTNESS_LOW = 30         # Below this = too dark
BRIGHTNESS_HIGH = 240       # Above this = overexposed
MIN_RESOLUTION = 100        # Minimum dimension in pixels

# Skin detection HSV ranges (for hand removal)
SKIN_HSV_LOWER = (0, 30, 60)
SKIN_HSV_UPPER = (25, 170, 255)
SKIN_AREA_THRESHOLD = 0.05  # If skin > 5% of image, flag for cleaning

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================
BATCH_SIZE = 16
NUM_WORKERS = 2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 7

# Progressive unfreezing
UNFREEZE_EPOCH = 5          # Unfreeze backbone after this many epochs
UNFREEZE_LR_FACTOR = 0.1   # LR for unfrozen layers = LR * this factor

# Train/Val/Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
SEED = 42

# ============================================================
# AUGMENTATION MULTIPLIER
# ============================================================
AUG_MULTIPLIER = 8  # Each training image generates ~8 augmented copies

# ImageNet normalization stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

"""
PyTorch Dataset & DataLoaders
=============================
Custom dataset classes with smart augmentation for crop pest classification.
Supports both single-stage (9-class) and hierarchical (crop → pest) modes.
"""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json

from src.config import (
    CLEANED_DATA_DIR, SPLITS_DIR, CLASS_MAPPING, CROP_LABELS,
    COTTON_LABELS, TOMATO_LABELS, RICE_LABELS,
    IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    TRAIN_RATIO, VAL_RATIO, SEED, BATCH_SIZE, NUM_WORKERS,
    IMG_EXTENSIONS
)


# ============================================================
# AUGMENTATION TRANSFORMS
# ============================================================

def get_train_transforms():
    """Training augmentations — aggressive but domain-aware."""
    return A.Compose([
        A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.7, 1.0), ratio=(0.85, 1.15)),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1),
            A.CLAHE(clip_limit=2.0, p=1),
        ], p=0.5),
        A.GaussNoise(var_limit=(10, 40), p=0.2),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1),
            A.MotionBlur(blur_limit=3, p=1),
        ], p=0.1),  # Very light blur only — we need to see pests
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.3),
        # ↑ VERY mild color jitter — pests are identified by color
        A.CoarseDropout(max_holes=4, max_height=20, max_width=20, 
                        fill_value=0, p=0.15),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms():
    """Validation/test transforms — resize + normalize only."""
    return A.Compose([
        A.Resize(height=IMG_SIZE, width=IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ============================================================
# DATASET CLASS
# ============================================================

class CropPestDataset(Dataset):
    """
    PyTorch Dataset for multi-crop pest classification.
    
    Args:
        image_paths: List of image file paths
        labels: List of integer labels
        crop_labels: Optional list of crop-level labels (for hierarchical mode)
        transform: Albumentations transform pipeline
        mode: 'full' (9-class), 'crop' (3-class crop ID), or 
              'pest_cotton'/'pest_tomato'/'pest_rice' (3-class per-crop)
    """
    
    def __init__(self, image_paths: List[str], labels: List[int],
                 crop_labels: Optional[List[int]] = None,
                 transform=None, mode: str = "full"):
        self.image_paths = image_paths
        self.labels = labels
        self.crop_labels = crop_labels
        self.transform = transform
        self.mode = mode
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        
        if image is None:
            # Fallback: return a blank image
            image = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        
        label = self.labels[idx]
        
        if self.crop_labels is not None:
            crop_label = self.crop_labels[idx]
            return image, label, crop_label
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for loss function."""
        labels_array = np.array(self.labels)
        class_counts = np.bincount(labels_array)
        total = len(labels_array)
        weights = total / (len(class_counts) * class_counts.astype(float))
        return torch.tensor(weights, dtype=torch.float32)


# ============================================================
# DATA SPLITTING & LOADING
# ============================================================

def create_splits(use_cleaned: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Create stratified train/val/test splits.
    Saves split info as CSV files for reproducibility.
    """
    # Scan the data directory
    data_dir = CLEANED_DATA_DIR if use_cleaned else None
    
    all_records = []
    
    if use_cleaned and CLEANED_DATA_DIR.exists():
        # Scan cleaned data directory
        for crop_dir in sorted(CLEANED_DATA_DIR.iterdir()):
            if not crop_dir.is_dir():
                continue
            crop_name = crop_dir.name
            crop_label = CROP_LABELS.get(crop_name, -1)
            
            for cond_dir in sorted(crop_dir.iterdir()):
                if not cond_dir.is_dir():
                    continue
                condition = cond_dir.name
                
                # Map to label index
                full_label = f"{crop_name}_{condition}"
                label_idx = None
                for cls_folder, cls_info in CLASS_MAPPING.items():
                    if cls_info["crop"] == crop_name and cls_info["condition"] == condition:
                        label_idx = cls_info["label_idx"]
                        break
                
                if label_idx is None:
                    continue
                
                # Get per-crop pest label
                pest_label_map = {
                    "Cotton": COTTON_LABELS,
                    "Tomato": TOMATO_LABELS,
                    "Rice": RICE_LABELS,
                }.get(crop_name, {})
                pest_label = pest_label_map.get(condition, -1)
                
                for img_file in sorted(cond_dir.iterdir()):
                    if img_file.suffix.lower() in IMG_EXTENSIONS:
                        all_records.append({
                            "filepath": str(img_file),
                            "crop": crop_name,
                            "condition": condition,
                            "full_label": full_label,
                            "label_idx": label_idx,
                            "crop_label": crop_label,
                            "pest_label": pest_label,
                        })
    
    if not all_records:
        raise ValueError("No images found! Run the cleaning pipeline first.")
    
    df = pd.DataFrame(all_records)
    
    # Stratified split: train/temp → temp split into val/test
    train_df, temp_df = train_test_split(
        df, test_size=(1 - TRAIN_RATIO),
        stratify=df["label_idx"], random_state=SEED
    )
    
    val_ratio_adjusted = VAL_RATIO / (1 - TRAIN_RATIO)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5,
        stratify=temp_df["label_idx"], random_state=SEED
    )
    
    # Save splits
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(SPLITS_DIR / "train.csv", index=False)
    val_df.to_csv(SPLITS_DIR / "val.csv", index=False)
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)
    
    print(f"Splits created — Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Train class distribution:\n{train_df['full_label'].value_counts().to_string()}")
    
    return {"train": train_df, "val": val_df, "test": test_df}


def get_weighted_sampler(labels: List[int]) -> WeightedRandomSampler:
    """Create a weighted sampler to handle class imbalance during training."""
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True
    )


def get_dataloaders(mode: str = "full", use_cleaned: bool = True) -> Dict[str, DataLoader]:
    """
    Create train/val/test DataLoaders.
    
    Args:
        mode: 'full' (9-class), 'crop' (3-class crop ID),
              'pest_cotton', 'pest_tomato', 'pest_rice' (3-class per-crop)
        use_cleaned: Whether to use cleaned or raw images
    """
    # Check if splits already exist
    if (SPLITS_DIR / "train.csv").exists():
        splits = {
            "train": pd.read_csv(SPLITS_DIR / "train.csv"),
            "val": pd.read_csv(SPLITS_DIR / "val.csv"),
            "test": pd.read_csv(SPLITS_DIR / "test.csv"),
        }
    else:
        splits = create_splits(use_cleaned)
    
    # Filter data based on mode
    def get_label_col(mode):
        if mode == "crop":
            return "crop_label"
        elif mode.startswith("pest_"):
            return "pest_label"
        return "label_idx"
    
    def filter_by_mode(df, mode):
        if mode == "pest_cotton":
            return df[df["crop"] == "Cotton"].copy()
        elif mode == "pest_tomato":
            return df[df["crop"] == "Tomato"].copy()
        elif mode == "pest_rice":
            return df[df["crop"] == "Rice"].copy()
        return df.copy()
    
    label_col = get_label_col(mode)
    
    dataloaders = {}
    for split_name, split_df in splits.items():
        filtered = filter_by_mode(split_df, mode)
        
        if len(filtered) == 0:
            continue
        
        is_train = (split_name == "train")
        transform = get_train_transforms() if is_train else get_val_transforms()
        
        dataset = CropPestDataset(
            image_paths=filtered["filepath"].tolist(),
            labels=filtered[label_col].astype(int).tolist(),
            crop_labels=filtered["crop_label"].astype(int).tolist() if "crop_label" in filtered else None,
            transform=transform,
            mode=mode,
        )
        
        sampler = None
        shuffle = False
        if is_train:
            sampler = get_weighted_sampler(filtered[label_col].astype(int).tolist())
        
        dataloaders[split_name] = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=is_train,
        )
    
    return dataloaders


if __name__ == "__main__":
    splits = create_splits(use_cleaned=True)
    loaders = get_dataloaders(mode="full")
    
    for name, loader in loaders.items():
        batch = next(iter(loader))
        images, labels = batch[0], batch[1]
        print(f"{name}: {len(loader.dataset)} images, batch shape: {images.shape}")

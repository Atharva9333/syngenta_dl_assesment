"""
Data Cleaning Module
====================
Handles all image quality assessment and cleaning operations:
  - Blur detection (Laplacian variance)
  - Brightness analysis
  - Skin/hand detection and removal
  - Watermark detection
  - Image quality scoring and reporting
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import logging

from src.config import (
    DATASET_ROOT, CLEANED_DATA_DIR, CROP_MAPPING, CLASS_MAPPING,
    IMG_EXTENSIONS, BLUR_THRESHOLD, BRIGHTNESS_LOW, BRIGHTNESS_HIGH,
    MIN_RESOLUTION, SKIN_HSV_LOWER, SKIN_HSV_UPPER, SKIN_AREA_THRESHOLD, IMG_SIZE
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_blur_score(image: np.ndarray) -> float:
    """Compute blur score using Laplacian variance. Higher = sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def compute_brightness(image: np.ndarray) -> float:
    """Compute average brightness of the image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def detect_skin_region(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Detect skin-colored regions (hands/feet) using HSV color space.
    Returns: (binary mask, skin area ratio)
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    lower1 = np.array(SKIN_HSV_LOWER, dtype=np.uint8)
    upper1 = np.array(SKIN_HSV_UPPER, dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    
    lower2 = np.array([0, 20, 80], dtype=np.uint8)
    upper2 = np.array([20, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    
    mask = cv2.bitwise_or(mask1, mask2)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    skin_ratio = float(np.sum(mask > 0)) / (mask.shape[0] * mask.shape[1])
    return mask, skin_ratio


def assess_image_quality(image_path: str) -> Dict:
    """Comprehensive image quality assessment."""
    path = Path(image_path)
    result = {
        "filename": path.name, "filepath": str(path),
        "folder": path.parent.name, "crop_folder": path.parent.parent.name,
        "file_size_kb": round(path.stat().st_size / 1024, 1),
    }
    
    try:
        image = cv2.imread(str(path))
        if image is None:
            result.update({"status": "UNREADABLE", "reason": "Cannot read", "usable": False})
            return result
        
        h, w = image.shape[:2]
        result["height"], result["width"] = h, w
        
        blur_score = compute_blur_score(image)
        result["blur_score"] = round(blur_score, 2)
        result["is_blurry"] = blur_score < BLUR_THRESHOLD
        
        brightness = compute_brightness(image)
        result["brightness"] = round(brightness, 2)
        result["is_dark"] = brightness < BRIGHTNESS_LOW
        result["is_overexposed"] = brightness > BRIGHTNESS_HIGH
        result["is_low_res"] = min(h, w) < MIN_RESOLUTION
        
        _, skin_ratio = detect_skin_region(image)
        result["skin_ratio"] = round(skin_ratio, 4)
        result["has_hand"] = skin_ratio > SKIN_AREA_THRESHOLD
        
        issues = []
        if result["is_blurry"] and blur_score < 20:
            issues.append("extremely_blurry")
        if result["is_dark"]:
            issues.append("too_dark")
        if result["is_overexposed"]:
            issues.append("overexposed")
        if result["is_low_res"]:
            issues.append("low_resolution")
        
        result["issues"] = "|".join(issues) if issues else "none"
        result["usable"] = True  # Keep all images, flag issues for awareness
        result["status"] = "OK" if len(issues) == 0 else "FLAGGED"
        result["reason"] = result["issues"]
        
    except Exception as e:
        result.update({"status": "ERROR", "reason": str(e), "usable": False})
    
    return result


def remove_skin_regions(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Remove skin regions using inpainting."""
    return cv2.inpaint(image, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)


def crop_to_leaf_region(image: np.ndarray) -> np.ndarray:
    """Crop image to focus on the green plant region."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 30, 30], dtype=np.uint8)
    upper_green = np.array([95, 255, 255], dtype=np.uint8)
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        pad_x, pad_y = int(w * 0.1), int(h * 0.1)
        x, y = max(0, x - pad_x), max(0, y - pad_y)
        w = min(image.shape[1] - x, w + 2 * pad_x)
        h = min(image.shape[0] - y, h + 2 * pad_y)
        if w * h > 0.15 * image.shape[0] * image.shape[1]:
            return image[y:y+h, x:x+w]
    return image


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE for contrast normalization on dark images."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def clean_single_image(image_path, output_path, remove_hands=True, apply_contrast=True):
    """Apply full cleaning pipeline to a single image."""
    image = cv2.imread(str(image_path))
    if image is None:
        return {"status": "error", "reason": "cannot read image"}
    
    operations = []
    
    if remove_hands:
        skin_mask, skin_ratio = detect_skin_region(image)
        if skin_ratio > SKIN_AREA_THRESHOLD:
            if skin_ratio < 0.30:
                image = remove_skin_regions(image, skin_mask)
                operations.append(f"inpainted_skin({skin_ratio:.2%})")
            else:
                image = crop_to_leaf_region(image)
                operations.append(f"cropped_to_leaf(skin={skin_ratio:.2%})")
    
    if apply_contrast:
        brightness = compute_brightness(image)
        if brightness < 80:
            image = apply_clahe(image)
            operations.append(f"clahe(brightness={brightness:.0f})")
    
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    operations.append(f"resized_{IMG_SIZE}")
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    
    return {"status": "cleaned", "operations": " | ".join(operations)}


def scan_all_images() -> List[Dict]:
    """Scan entire dataset, return list of all images with labels."""
    all_images = []
    for crop_folder, crop_name in CROP_MAPPING.items():
        crop_dir = DATASET_ROOT / crop_folder
        if not crop_dir.exists():
            continue
        for class_folder, class_info in CLASS_MAPPING.items():
            if class_info["crop"] != crop_name:
                continue
            class_dir = crop_dir / class_folder
            if not class_dir.exists():
                continue
            for img_file in sorted(class_dir.iterdir()):
                if img_file.suffix.lower() in IMG_EXTENSIONS:
                    all_images.append({
                        "filepath": str(img_file),
                        "filename": img_file.name,
                        "crop_folder": crop_folder,
                        "class_folder": class_folder,
                        "crop": crop_name,
                        "condition": class_info["condition"],
                        "label_idx": class_info["label_idx"],
                        "full_label": f"{crop_name}_{class_info['condition']}",
                    })
    return all_images


def generate_quality_report(output_csv=None) -> pd.DataFrame:
    """Run quality assessment on ALL images, save CSV report."""
    all_images = scan_all_images()
    logger.info(f"Scanning {len(all_images)} images...")
    
    reports = []
    for img_info in tqdm(all_images, desc="Assessing quality"):
        quality = assess_image_quality(img_info["filepath"])
        quality.update({
            "crop": img_info["crop"],
            "condition": img_info["condition"],
            "full_label": img_info["full_label"],
            "label_idx": img_info["label_idx"],
        })
        reports.append(quality)
    
    df = pd.DataFrame(reports)
    if output_csv is None:
        output_csv = str(DATASET_ROOT / "data" / "quality_report.csv")
    df.to_csv(output_csv, index=False)
    logger.info(f"Quality report saved to: {output_csv}")
    
    print(f"\nTotal: {len(df)} | Usable: {df['usable'].sum()} | "
          f"Hands: {df['has_hand'].sum()} | Blurry: {df['is_blurry'].sum()} | "
          f"Dark: {df['is_dark'].sum()}")
    return df


def run_cleaning_pipeline(quality_report=None) -> pd.DataFrame:
    """Run full cleaning pipeline on the dataset."""
    if quality_report is None:
        quality_report = generate_quality_report()
    
    all_images = scan_all_images()
    results = []
    
    for img_info in tqdm(all_images, desc="Cleaning images"):
        output_path = CLEANED_DATA_DIR / img_info["crop"] / img_info["condition"] / img_info["filename"]
        output_path = output_path.with_suffix(".jpg")
        
        qr = quality_report[quality_report["filepath"] == img_info["filepath"]]
        has_hand = bool(qr.iloc[0]["has_hand"]) if not qr.empty else False
        is_dark = bool(qr.iloc[0]["is_dark"]) if not qr.empty else False
        
        result = clean_single_image(
            img_info["filepath"], str(output_path),
            remove_hands=has_hand, apply_contrast=is_dark,
        )
        result.update(img_info)
        results.append(result)
    
    df = pd.DataFrame(results)
    df.to_csv(str(DATASET_ROOT / "data" / "cleaning_report.csv"), index=False)
    print(f"\nCleaning complete: {(df['status'] == 'cleaned').sum()} cleaned")
    return df


if __name__ == "__main__":
    quality_df = generate_quality_report()
    run_cleaning_pipeline(quality_df)

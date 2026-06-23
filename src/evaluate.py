"""
Evaluation & Explainability
============================
Generates:
  - Classification report (precision, recall, F1)
  - Confusion matrix visualization
  - Training curves plot
  - Grad-CAM heatmap visualizations
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm
import cv2
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    MODELS_DIR, RESULTS_DIR, GRADCAM_DIR, CLASS_NAMES, CROP_CLASS_NAMES,
    IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
)
from src.model import build_model
from src.dataset import get_dataloaders, get_val_transforms

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 8)
plt.rcParams['font.size'] = 12


# ============================================================
# PREDICTION & METRICS
# ============================================================

@torch.no_grad()
def get_predictions(model, dataloader, device):
    """Get all predictions and ground truth from a dataloader."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    for batch in tqdm(dataloader, desc="Predicting", leave=False):
        images, labels = batch[0].to(device), batch[1].to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def evaluate_model(mode: str = "full", split: str = "test") -> dict:
    """
    Full evaluation pipeline for a trained model.
    
    Args:
        mode: Model mode ('full', 'crop', 'pest_cotton', etc.)
        split: Which split to evaluate on ('val' or 'test')
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = build_model(mode=mode, pretrained=False, freeze_backbone=False)
    model_path = MODELS_DIR / f"{mode}_classifier.pth"
    
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return {}
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    print(f"\nLoaded model from epoch {checkpoint.get('epoch', '?')} "
          f"(val_acc={checkpoint.get('val_acc', 0):.4f})")
    
    # Get dataloader
    dataloaders = get_dataloaders(mode=mode, use_cleaned=True)
    test_loader = dataloaders.get(split)
    
    if test_loader is None:
        print(f"No {split} dataloader available")
        return {}
    
    # Get predictions
    preds, labels, probs = get_predictions(model, test_loader, device)
    
    # Get class names
    if mode == "crop":
        class_names = CROP_CLASS_NAMES
    elif mode == "pest_cotton":
        class_names = ["Aphids", "Healthy", "Jassids"]
    elif mode == "pest_tomato":
        class_names = ["Healthy", "Thrips", "Whitefly"]
    elif mode == "pest_rice":
        class_names = ["Healthy", "YellowStemBorer", "BrownSpot"]
    else:
        class_names = CLASS_NAMES
    
    # Classification report
    unique_labels = sorted(set(labels))
    report = classification_report(
        labels, preds,
        target_names=[class_names[i] for i in unique_labels] if max(unique_labels) < len(class_names) else None,
        digits=4, output_dict=True
    )
    report_text = classification_report(
        labels, preds,
        target_names=[class_names[i] for i in unique_labels] if max(unique_labels) < len(class_names) else None,
        digits=4
    )
    
    # Save text report
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = RESULTS_DIR / f"{mode}_classification_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Classification Report — {mode} model\n")
        f.write(f"Split: {split}\n")
        f.write(f"{'='*60}\n\n")
        f.write(report_text)
    
    print(f"\n{report_text}")
    
    # Overall metrics
    accuracy = np.mean(preds == labels)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_weighted = f1_score(labels, preds, average="weighted")
    
    print(f"\nAccuracy: {accuracy:.4f} | F1 Macro: {f1_macro:.4f} | F1 Weighted: {f1_weighted:.4f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(labels, preds, class_names, mode)
    
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "report": report,
        "predictions": preds,
        "labels": labels,
        "probabilities": probs,
    }


# ============================================================
# VISUALIZATION
# ============================================================

def plot_confusion_matrix(labels, preds, class_names, mode="full"):
    """Plot and save a beautiful confusion matrix."""
    unique = sorted(set(labels))
    names = [class_names[i] if i < len(class_names) else f"Class_{i}" for i in unique]
    
    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title(f'Confusion Matrix (Counts) — {mode}', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('True', fontsize=12)
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn',
                xticklabels=names, yticklabels=names, ax=axes[1],
                vmin=0, vmax=1)
    axes[1].set_title(f'Confusion Matrix (Normalized) — {mode}', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('True', fontsize=12)
    
    plt.tight_layout()
    save_path = RESULTS_DIR / f"{mode}_confusion_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")


def plot_training_curves(mode: str = "full"):
    """Plot training loss and accuracy curves from saved history."""
    history_path = RESULTS_DIR / f"{mode}_training_history.csv"
    
    if not history_path.exists():
        print(f"No training history found: {history_path}")
        return
    
    df = pd.read_csv(history_path)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Loss curves
    axes[0].plot(df["epoch"], df["train_loss"], 'b-', linewidth=2, label='Train Loss')
    axes[0].plot(df["epoch"], df["val_loss"], 'r-', linewidth=2, label='Val Loss')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Loss Curves', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[1].plot(df["epoch"], df["train_acc"], 'b-', linewidth=2, label='Train Acc')
    axes[1].plot(df["epoch"], df["val_acc"], 'r-', linewidth=2, label='Val Acc')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Accuracy Curves', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    # Learning rate
    axes[2].plot(df["epoch"], df["lr"], 'g-', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Learning Rate', fontsize=12)
    axes[2].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(f'Training Curves — {mode} Classifier', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_path = RESULTS_DIR / f"{mode}_training_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to: {save_path}")


# ============================================================
# GRAD-CAM VISUALIZATION
# ============================================================

def generate_gradcam(model, image_tensor, target_class, device):
    """
    Generate Grad-CAM heatmap for a single image.
    Shows which regions the model focuses on for its prediction.
    """
    model.eval()
    image_tensor = image_tensor.unsqueeze(0).repeat(2, 1, 1, 1).to(device)
    image_tensor.requires_grad_(True)
    
    # Get the last conv layer (EfficientNet's final features)
    # For timm models, we need the features before global avg pooling
    features = None
    gradients = None
    
    def forward_hook(module, input, output):
        nonlocal features
        features = output
    
    def backward_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]
    
    # Register hooks on the last conv block
    target_layer = None
    for name, module in model.backbone.named_modules():
        if isinstance(module, nn.Conv2d):
            target_layer = module
    
    if target_layer is None:
        return None
    
    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)
    
    # Forward pass
    output = model(image_tensor)
    
    # Backward pass for target class
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0, target_class] = 1
    one_hot[1, target_class] = 1
    output.backward(gradient=one_hot)
    
    # Compute Grad-CAM (using only the first sample of the batch)
    if features is not None and gradients is not None:
        weights = torch.mean(gradients[0:1], dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * features[0:1], dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().detach().numpy()
        
        # Normalize
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        
        # Resize to image size
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    else:
        cam = np.zeros((IMG_SIZE, IMG_SIZE))
    
    fwd_handle.remove()
    bwd_handle.remove()
    
    return cam


def denormalize_image(tensor):
    """Convert normalized tensor back to displayable image."""
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    img = np.clip(img, 0, 1)
    return img


def visualize_gradcam_samples(mode="full", num_samples=8):
    """Generate Grad-CAM visualizations for sample test images."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = build_model(mode=mode, pretrained=False, freeze_backbone=False)
    model_path = MODELS_DIR / f"{mode}_classifier.pth"
    
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    dataloaders = get_dataloaders(mode=mode, use_cleaned=True)
    test_loader = dataloaders.get("test", dataloaders.get("val"))
    
    if test_loader is None:
        return
    
    class_names = CLASS_NAMES if mode == "full" else CROP_CLASS_NAMES
    
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get a batch of samples
    batch = next(iter(test_loader))
    images, labels = batch[0], batch[1]
    num_samples = min(num_samples, len(images))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
    if num_samples == 1:
        axes = axes[np.newaxis, :]
    
    for i in range(num_samples):
        img_tensor = images[i]
        true_label = labels[i].item()
        
        # Get prediction
        with torch.no_grad():
            output = model(img_tensor.unsqueeze(0).to(device))
            pred_label = torch.argmax(output, 1).item()
            confidence = torch.softmax(output, 1).max().item()
        
        # Generate Grad-CAM
        cam = generate_gradcam(model, img_tensor, pred_label, device)
        
        # Denormalize image for display
        img_display = denormalize_image(img_tensor)
        
        # Original image
        axes[i, 0].imshow(img_display)
        true_name = class_names[true_label] if true_label < len(class_names) else f"Class {true_label}"
        axes[i, 0].set_title(f'True: {true_name}', fontsize=11, fontweight='bold')
        axes[i, 0].axis('off')
        
        # Grad-CAM heatmap
        if cam is not None:
            axes[i, 1].imshow(cam, cmap='jet')
            axes[i, 1].set_title('Grad-CAM Heatmap', fontsize=11)
        axes[i, 1].axis('off')
        
        # Overlay
        if cam is not None:
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
            overlay = 0.5 * img_display + 0.5 * heatmap
            overlay = np.clip(overlay, 0, 1)
            axes[i, 2].imshow(overlay)
        
        pred_name = class_names[pred_label] if pred_label < len(class_names) else f"Class {pred_label}"
        color = "green" if pred_label == true_label else "red"
        axes[i, 2].set_title(f'Pred: {pred_name} ({confidence:.1%})',
                              fontsize=11, fontweight='bold', color=color)
        axes[i, 2].axis('off')
    
    plt.suptitle(f'Grad-CAM Explanations — {mode} Model\n'
                 f'(Green = Correct, Red = Wrong)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = GRADCAM_DIR / f"{mode}_gradcam_examples.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Grad-CAM visualizations saved to: {save_path}")


# ============================================================
# FULL EVALUATION PIPELINE
# ============================================================

def run_full_evaluation(mode: str = "full"):
    """Run complete evaluation pipeline."""
    print(f"\n{'='*60}")
    print(f"FULL EVALUATION — {mode} Classifier")
    print(f"{'='*60}")
    
    # 1. Training curves
    print("\nGenerating training curves...")
    plot_training_curves(mode)
    
    # 2. Test set evaluation
    print("\nEvaluating on test set...")
    results = evaluate_model(mode=mode, split="test")
    
    # 3. Grad-CAM
    print("\nGenerating Grad-CAM visualizations...")
    visualize_gradcam_samples(mode=mode)
    
    return results


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    run_full_evaluation(mode)

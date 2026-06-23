"""
Training Script
===============
Handles model training with:
  - Progressive unfreezing of backbone
  - Class-weighted loss for imbalanced data
  - Cosine annealing LR schedule
  - Early stopping
  - Training curve logging
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import time
import json

from src.config import (
    MODELS_DIR, RESULTS_DIR, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE, UNFREEZE_EPOCH, UNFREEZE_LR_FACTOR, SEED,
    CLASS_NAMES, CROP_CLASS_NAMES
)
from src.model import build_model, count_parameters, CropPestClassifier
from src.dataset import get_dataloaders


def set_seed(seed: int = SEED):
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, dataloader, criterion, optimizer, device, desc="Train"):
    """Train for one epoch, return avg loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=desc, leave=False)
    for batch in pbar:
        images, labels = batch[0].to(device), batch[1].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.4f}"})
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, dataloader, criterion, device, desc="Val"):
    """Validate model, return avg loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch in tqdm(dataloader, desc=desc, leave=False):
        images, labels = batch[0].to(device), batch[1].to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return running_loss / total, correct / total


def train_model(mode: str = "full", num_epochs: int = NUM_EPOCHS,
                resume_path: str = None) -> dict:
    """
    Main training function.
    
    Args:
        mode: 'full', 'crop', 'pest_cotton', 'pest_tomato', 'pest_rice'
        num_epochs: Number of training epochs
        resume_path: Path to checkpoint to resume from
    
    Returns:
        Dictionary with training history and best metrics
    """
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"TRAINING — Mode: {mode} | Device: {device}")
    print(f"{'='*60}")
    
    # Build model
    model = build_model(mode=mode, pretrained=True, freeze_backbone=True)
    model = model.to(device)
    params = count_parameters(model)
    print(f"Parameters: {params['total_M']} total, {params['trainable_M']} trainable")
    
    # Get dataloaders
    dataloaders = get_dataloaders(mode=mode, use_cleaned=True)
    train_loader = dataloaders["train"]
    val_loader = dataloaders.get("val", None)
    
    # Class weights from training data
    train_labels = train_loader.dataset.labels
    class_weights = train_loader.dataset.get_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"Class weights: {class_weights.cpu().numpy().round(3)}")
    
    # Optimizer — only classifier head initially
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training history
    history = {
        "epoch": [], "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "lr": []
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_save_name = f"{mode}_classifier.pth"
    best_model_path = MODELS_DIR / model_save_name
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        
        # Progressive unfreezing
        if epoch == UNFREEZE_EPOCH and isinstance(model, CropPestClassifier):
            print(f"\nUnfreezing backbone at epoch {epoch}")
            model.unfreeze_backbone()
            # Reset optimizer with differential LR
            optimizer = Adam(
                model.get_optimizer_param_groups(LEARNING_RATE, UNFREEZE_LR_FACTOR),
                weight_decay=WEIGHT_DECAY
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - epoch)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            desc=f"Epoch {epoch+1}/{num_epochs} [Train]"
        )
        
        # Validate
        val_loss, val_acc = 0.0, 0.0
        if val_loader:
            val_loss, val_acc = validate(
                model, val_loader, criterion, device,
                desc=f"Epoch {epoch+1}/{num_epochs} [Val]"
            )
        
        scheduler.step()
        elapsed = time.time() - epoch_start
        
        # Log
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)
        
        print(f"Epoch {epoch+1:3d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "mode": mode,
            }, best_model_path)
            print(f"  New best model saved (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch+1} "
                      f"(no improvement for {EARLY_STOPPING_PATIENCE} epochs)")
                break
    
    # Save training history
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_df = pd.DataFrame(history)
    history_df.to_csv(RESULTS_DIR / f"{mode}_training_history.csv", index=False)
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE — Best Val Acc: {best_val_acc:.4f} (Epoch {best_epoch})")
    print(f"Model saved to: {best_model_path}")
    print(f"{'='*60}")
    
    return {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "history": history,
        "model_path": str(best_model_path),
    }


def train_hierarchical():
    """
    Train the full hierarchical pipeline:
      1. Crop classifier (3-class)
      2. Cotton pest classifier (3-class)
      3. Tomato pest classifier (3-class)
      4. Rice pest classifier (3-class)
    """
    results = {}
    
    # Stage 1: Crop identification
    print("\n" + "=" * 30)
    print("STAGE 1: Training Crop Identifier")
    print("=" * 30)
    results["crop"] = train_model(mode="crop", num_epochs=NUM_EPOCHS)
    
    # Stage 2: Per-crop pest classifiers
    for crop in ["cotton", "tomato", "rice"]:
        print(f"\n" + "=" * 30)
        print(f"STAGE 2: Training {crop.title()} Pest Classifier")
        print("=" * 30)
        results[f"pest_{crop}"] = train_model(mode=f"pest_{crop}", num_epochs=NUM_EPOCHS)
    
    # Save summary
    summary = {k: {"best_val_acc": v["best_val_acc"], "best_epoch": v["best_epoch"]}
               for k, v in results.items()}
    
    with open(RESULTS_DIR / "hierarchical_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 60)
    print("HIERARCHICAL TRAINING COMPLETE")
    for name, res in results.items():
        print(f"  {name}: Best Val Acc = {res['best_val_acc']:.4f} (Epoch {res['best_epoch']})")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    import sys
    
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    
    if mode == "hierarchical":
        train_hierarchical()
    else:
        train_model(mode=mode)

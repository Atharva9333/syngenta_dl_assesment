"""
Model Architecture
==================
EfficientNet-B0 based classifiers with two approaches:
  A) Single-stage 9-class classifier  
  B) Hierarchical: Crop ID (3-class) → Per-crop Pest Classifier (3-class each)
"""

import torch
import torch.nn as nn
import timm
from typing import Optional


class CropPestClassifier(nn.Module):
    """
    Transfer learning classifier using EfficientNet-B0 backbone.
    
    Args:
        num_classes: Number of output classes
        backbone: timm model name (default: efficientnet_b0)
        pretrained: Whether to use ImageNet pretrained weights
        dropout: Dropout rate for the classification head
        freeze_backbone: Whether to freeze backbone initially
    """
    
    def __init__(self, num_classes: int = 9, backbone: str = "efficientnet_b0",
                 pretrained: bool = True, dropout: float = 0.4,
                 freeze_backbone: bool = True):
        super().__init__()
        
        self.num_classes = num_classes
        self.backbone_name = backbone
        
        # Load pretrained backbone
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0  # No head
        )
        self.feature_dim = self.backbone.num_features  # e.g., 1280 for efficientnet_b0
        
        # Freeze backbone if requested (for initial training)
        if freeze_backbone:
            self.freeze_backbone()
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.75),
            nn.Linear(256, num_classes),
        )
        
        # Initialize classifier weights
        self._init_weights()
    
    def _init_weights(self):
        """He initialization for classifier head."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def freeze_backbone(self):
        """Freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self, unfreeze_from: int = -2):
        """
        Unfreeze backbone layers progressively.
        unfreeze_from: Negative index — unfreeze last N blocks.
        """
        # First unfreeze all
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def get_optimizer_param_groups(self, lr: float, backbone_lr_factor: float = 0.1):
        """
        Return parameter groups with different learning rates.
        Backbone uses lower LR than classifier head.
        """
        return [
            {"params": self.backbone.parameters(), "lr": lr * backbone_lr_factor},
            {"params": self.classifier.parameters(), "lr": lr},
        ]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # (B, feature_dim)
        logits = self.classifier(features)  # (B, num_classes)
        return logits
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract backbone features (for visualization/analysis)."""
        with torch.no_grad():
            return self.backbone(x)


class HierarchicalClassifier(nn.Module):
    """
    Two-stage hierarchical classifier:
      Stage 1: Identify the crop (Cotton/Tomato/Rice)
      Stage 2: Identify the pest/condition for that specific crop
    
    This mirrors real-world agricultural diagnosis workflow.
    """
    
    def __init__(self, pretrained: bool = True, freeze_backbone: bool = True):
        super().__init__()
        
        # Stage 1: Crop Identifier (3 classes)
        self.crop_classifier = CropPestClassifier(
            num_classes=3, pretrained=pretrained,
            freeze_backbone=freeze_backbone, dropout=0.3
        )
        
        # Stage 2: Per-crop pest classifiers (3 classes each)
        self.cotton_classifier = CropPestClassifier(
            num_classes=3, pretrained=pretrained,
            freeze_backbone=freeze_backbone, dropout=0.4
        )
        self.tomato_classifier = CropPestClassifier(
            num_classes=3, pretrained=pretrained,
            freeze_backbone=freeze_backbone, dropout=0.4
        )
        self.rice_classifier = CropPestClassifier(
            num_classes=3, pretrained=pretrained,
            freeze_backbone=freeze_backbone, dropout=0.4
        )
        
        self.pest_classifiers = {
            0: self.cotton_classifier,  # Cotton
            1: self.tomato_classifier,  # Tomato
            2: self.rice_classifier,    # Rice
        }
    
    def forward(self, x: torch.Tensor, stage: str = "crop",
                crop_idx: Optional[int] = None) -> torch.Tensor:
        """
        Forward pass for the specified stage.
        
        Args:
            x: Input images (B, C, H, W)
            stage: 'crop' for Stage 1, 'pest' for Stage 2
            crop_idx: Which crop's pest classifier to use (0=Cotton, 1=Tomato, 2=Rice)
        """
        if stage == "crop":
            return self.crop_classifier(x)
        elif stage == "pest" and crop_idx is not None:
            return self.pest_classifiers[crop_idx](x)
        else:
            raise ValueError(f"Invalid stage '{stage}' or missing crop_idx")
    
    def predict(self, x: torch.Tensor) -> dict:
        """
        Full two-stage prediction pipeline.
        Returns crop prediction and pest prediction.
        """
        # Stage 1: Identify crop
        crop_logits = self.crop_classifier(x)
        crop_probs = torch.softmax(crop_logits, dim=1)
        crop_preds = torch.argmax(crop_probs, dim=1)
        
        # Stage 2: For each sample, use the appropriate pest classifier
        batch_size = x.size(0)
        pest_logits = torch.zeros(batch_size, 3, device=x.device)
        
        for i in range(batch_size):
            crop_idx = crop_preds[i].item()
            pest_logits[i] = self.pest_classifiers[crop_idx](x[i:i+1]).squeeze(0)
        
        pest_probs = torch.softmax(pest_logits, dim=1)
        pest_preds = torch.argmax(pest_probs, dim=1)
        
        return {
            "crop_logits": crop_logits,
            "crop_probs": crop_probs,
            "crop_preds": crop_preds,
            "pest_logits": pest_logits,
            "pest_probs": pest_probs,
            "pest_preds": pest_preds,
        }


def build_model(mode: str = "full", pretrained: bool = True,
                freeze_backbone: bool = True) -> nn.Module:
    """
    Factory function to build the appropriate model.
    
    Args:
        mode: 'full' (9-class), 'crop' (3-class), 
              'pest_cotton'/'pest_tomato'/'pest_rice' (3-class),
              'hierarchical' (two-stage)
    """
    if mode == "hierarchical":
        return HierarchicalClassifier(pretrained=pretrained, 
                                       freeze_backbone=freeze_backbone)
    
    num_classes_map = {
        "full": 9,
        "crop": 3,
        "pest_cotton": 3,
        "pest_tomato": 3,
        "pest_rice": 3,
    }
    
    num_classes = num_classes_map.get(mode, 9)
    return CropPestClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )


def count_parameters(model: nn.Module) -> dict:
    """Count trainable and total parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "total_M": f"{total / 1e6:.2f}M",
        "trainable_M": f"{trainable / 1e6:.2f}M",
    }


if __name__ == "__main__":
    # Quick test
    model = build_model(mode="full")
    params = count_parameters(model)
    print(f"Full 9-class model: {params}")
    
    x = torch.randn(4, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")  # Should be (4, 9)
    
    # Hierarchical model
    h_model = build_model(mode="hierarchical")
    result = h_model.predict(x)
    print(f"Crop preds: {result['crop_preds']}, Pest preds: {result['pest_preds']}")

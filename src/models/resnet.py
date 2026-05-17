"""
ResNet-50 multi-label classifier for chest X-ray pathology detection.

The forward pass returns raw logits (no sigmoid). BCEWithLogitsLoss is used
during training for numerical stability. Apply torch.sigmoid() at inference
time to obtain probabilities.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights


class ResNetClassifier(nn.Module):
    """ResNet-50 backbone adapted for multi-label chest X-ray classification.

    The original fully-connected head is replaced with a dropout + linear
    layer that outputs 14 logits (one per pathology).

    Args:
        num_classes: Number of output classes. Default 14 (ChestX-ray14).
        pretrained:  Load ImageNet pre-trained weights. Default True.
        dropout:     Dropout probability before the final linear layer.
    """

    def __init__(
        self,
        num_classes: int = 14,
        pretrained: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Remove the original classification head
        in_features = backbone.fc.in_features  # 2048 for ResNet-50
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            Raw logits of shape (B, num_classes). No sigmoid applied.
        """
        features = self.backbone(x)        # (B, 2048)
        logits = self.classifier(features)  # (B, 14)
        return logits

    def get_cam_layer(self) -> nn.Module:
        """Return the target layer for Grad-CAM visualisation.

        Returns the last residual block of layer4, whose feature maps
        have spatial resolution H/32 x W/32 and are rich in semantic
        content (pathology-related texture, shape, and density cues).
        """
        return self.backbone.layer4[-1]

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"ResNetClassifier("
            f"num_classes={self.num_classes}, "
            f"params={total:,}, "
            f"trainable={trainable:,})"
        )

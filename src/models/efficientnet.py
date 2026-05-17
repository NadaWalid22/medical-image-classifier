"""
EfficientNet-B3 multi-label classifier for chest X-ray pathology detection.

EfficientNet-B3 offers a strong accuracy/parameter trade-off and is a common
baseline in medical imaging literature. The forward pass returns raw logits —
apply torch.sigmoid() at inference time to get per-class probabilities.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B3_Weights


class EfficientNetClassifier(nn.Module):
    """EfficientNet-B3 backbone adapted for multi-label chest X-ray classification.

    The default classifier head is replaced with a dropout + linear layer
    producing 14 logits (one per pathology).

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

        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)

        # EfficientNet uses backbone.classifier[-1] as the final linear layer
        in_features = backbone.classifier[-1].in_features  # 1536 for B3

        # Replace the full classifier block
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        self.backbone = backbone
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input image tensor of shape (B, 3, H, W).

        Returns:
            Raw logits of shape (B, num_classes). No sigmoid applied.
        """
        return self.backbone(x)  # (B, 14)

    def get_cam_layer(self) -> nn.Module:
        """Return the target layer for Grad-CAM visualisation.

        Returns the last convolutional block of the EfficientNet feature
        extractor. This block produces the highest-level spatial feature
        maps before global average pooling.
        """
        # backbone.features is a Sequential of MBConv blocks
        return self.backbone.features[-1]

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"EfficientNetClassifier("
            f"num_classes={self.num_classes}, "
            f"params={total:,}, "
            f"trainable={trainable:,})"
        )

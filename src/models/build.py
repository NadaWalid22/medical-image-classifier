"""
Model factory for the chest X-ray classifier.

Usage:
    from src.models import build_model

    model = build_model("resnet50", num_classes=14, pretrained=True)
    model = build_model("efficientnet", dropout=0.4)
"""

import torch.nn as nn

from .resnet import ResNetClassifier
from .efficientnet import EfficientNetClassifier

_MODEL_REGISTRY = {
    "resnet50": ResNetClassifier,
    "resnet": ResNetClassifier,
    "efficientnet": EfficientNetClassifier,
    "efficientnet_b3": EfficientNetClassifier,
    "efficientnetb3": EfficientNetClassifier,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """Instantiate a model by name.

    Args:
        name:    Model identifier. Supported values:
                   'resnet50' / 'resnet'        → ResNetClassifier
                   'efficientnet' / 'efficientnet_b3' → EfficientNetClassifier
        **kwargs: Keyword arguments forwarded to the model constructor
                  (e.g. num_classes, pretrained, dropout).

    Returns:
        Instantiated nn.Module.

    Raises:
        ValueError: If `name` is not in the registry.

    Example:
        >>> model = build_model("resnet50", num_classes=14, dropout=0.5)
        >>> model = build_model("efficientnet", pretrained=False)
    """
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model '{name}'. Available models: {available}"
        )

    model_cls = _MODEL_REGISTRY[key]
    return model_cls(**kwargs)


def list_models() -> list:
    """Return a sorted list of unique registered model names."""
    # Return canonical names only (deduplicated)
    seen = set()
    canonical = []
    for cls in _MODEL_REGISTRY.values():
        if cls not in seen:
            seen.add(cls)
            canonical.append(cls.__name__)
    return sorted(canonical)

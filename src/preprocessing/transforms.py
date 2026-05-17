"""
Image transforms for chest X-ray preprocessing.

ImageNet mean/std are used because all backbone models (ResNet, EfficientNet)
were pre-trained on ImageNet. Even though X-rays are grayscale in nature,
converting to 3-channel RGB and normalising with ImageNet statistics is
standard practice in medical imaging transfer-learning pipelines.
"""

from torchvision import transforms

# ImageNet normalisation constants (RGB channels)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(split: str, image_size: int = 224) -> transforms.Compose:
    """Return the appropriate torchvision transform pipeline for a data split.

    Args:
        split:      One of 'train', 'val', or 'test'.
        image_size: Target spatial resolution (square). Default 224.

    Returns:
        A ``transforms.Compose`` object ready to be passed to a Dataset.

    Training augmentations (applied only to 'train' split):
        - Random horizontal flip   — chest anatomy is symmetric
        - Random rotation ±10°     — accounts for patient positioning
        - Color jitter             — scanner / exposure variation

    Val / test transforms:
        - Resize to image_size + 32, then center-crop to image_size
          (standard practice for ImageNet-pretrained models)
    """
    assert split in ("train", "val", "test"), f"Unknown split: '{split}'"

    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if split == "train":
        return transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.1,
                    hue=0.02,
                ),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )

    # val / test — deterministic
    return transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )

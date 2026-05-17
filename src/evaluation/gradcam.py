"""
Gradient-weighted Class Activation Mapping (Grad-CAM) implementation.

Reference:
    Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
    Gradient-based Localization", ICCV 2017.
    https://arxiv.org/abs/1610.02391

This is a from-scratch implementation using PyTorch hooks — no external
CAM library is required. The heatmap highlights the image regions that
most strongly activated the predicted pathology class.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Compute Grad-CAM heatmaps for any CNN model with a spatial feature map.

    Usage:
        cam = GradCAM(model, target_layer=model.get_cam_layer())
        heatmap = cam.generate(image_tensor, class_idx=3)
        overlay = overlay_heatmap(original_image_np, heatmap)

    Args:
        model:        Trained nn.Module (must remain in eval mode for inference).
        target_layer: The convolutional layer to hook. Use model.get_cam_layer()
                      for ResNetClassifier and EfficientNetClassifier.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None  # forward hook output
        self._gradients: Optional[torch.Tensor] = None    # backward hook output

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    # ------------------------------------------------------------------
    # Hook callbacks
    # ------------------------------------------------------------------

    def _save_activation(self, module, input, output):
        """Forward hook: save the feature map produced by target_layer."""
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Backward hook: save the gradient flowing into target_layer."""
        self._gradients = grad_output[0].detach()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, image_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Compute the Grad-CAM heatmap for a given class.

        Args:
            image_tensor: Preprocessed image tensor of shape (1, 3, H, W) or
                          (3, H, W). A batch dimension will be added if absent.
            class_idx:    Index of the target class (0-based) to visualise.

        Returns:
            Normalised heatmap as a float32 numpy array of shape (H, W)
            with values in [0, 1]. H, W match the spatial size of the
            input image (not the feature map).
        """
        # Ensure batch dimension
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        image_tensor = image_tensor.to(device)

        self.model.eval()
        image_tensor.requires_grad_(False)

        # Forward pass — hooks capture activations
        logits = self.model(image_tensor)  # (1, num_classes)

        # Backward pass on the target class logit — hooks capture gradients
        self.model.zero_grad()
        target_score = logits[0, class_idx]
        target_score.backward()

        # Activations and gradients: (1, C, h, w)
        activations = self._activations   # feature map from target_layer
        gradients = self._gradients       # ∂score/∂activations

        if activations is None or gradients is None:
            raise RuntimeError(
                "Hooks did not capture activations/gradients. "
                "Make sure target_layer is part of the forward graph."
            )

        # Global average pool the gradients over spatial dimensions → (1, C)
        weights = gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of feature maps
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)

        # ReLU: keep only positive contributions (features that support the class)
        cam = F.relu(cam)

        # Upsample to input image size
        h, w = image_tensor.shape[2], image_tensor.shape[3]
        cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()   # (H, W)

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    def remove_hooks(self) -> None:
        """Deregister forward and backward hooks. Call when done to free memory."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def __del__(self):
        try:
            self.remove_hooks()
        except Exception:
            pass


# ------------------------------------------------------------------
# Standalone utility function (no class needed)
# ------------------------------------------------------------------

def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a Grad-CAM heatmap over the original image.

    Args:
        image:    Original image as uint8 RGB numpy array, shape (H, W, 3).
                  If float in [0, 1], it will be converted automatically.
        heatmap:  Normalised heatmap, shape (H, W), values in [0, 1].
        alpha:    Heatmap transparency. 0 = invisible, 1 = fully opaque.
        colormap: OpenCV colormap constant. Default COLORMAP_JET (blue-red).

    Returns:
        Blended uint8 RGB image of shape (H, W, 3).
    """
    # Ensure image is uint8 RGB
    if image.dtype != np.uint8:
        image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image.squeeze(-1), cv2.COLOR_GRAY2RGB)

    # Resize heatmap to match image if needed
    h, w = image.shape[:2]
    if heatmap.shape != (h, w):
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # Apply colormap to heatmap (uint8 0-255, BGR output from OpenCV)
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored_bgr, cv2.COLOR_BGR2RGB)

    # Alpha blend: overlay on the original image
    blended = cv2.addWeighted(image, 1.0 - alpha, heatmap_colored_rgb, alpha, 0)
    return blended

"""Shared constants, model builder, and mask/overlay helpers for road segmentation."""

import cv2
import numpy as np
import torch

IMG_SIZE = (384, 288)  # (width, height) for OpenCV resize
NUM_CLASSES = 5
CLASS_NAMES = ["Road", "Lane", "Undrivable", "Movable(Car)", "MyCar"]

COLOR_MAP = {
    (64, 32, 32): 0,    # Road
    (255, 0, 0): 1,     # Lane markings
    (128, 128, 96): 2,  # Undrivable
    (0, 255, 102): 3,   # Movable (cars, etc.)
    (204, 0, 255): 4,   # My car (hood)
}

PALETTE = np.array(
    [
        [64, 32, 32],    # 0: Road (Dark Brown)
        [255, 0, 0],     # 1: Lane (Red)
        [128, 128, 96],  # 2: Undrivable (Grey)
        [0, 255, 102],   # 3: Movable / Cars (Green)
        [204, 0, 255],   # 4: My Car (Purple)
    ],
    dtype=np.uint8,
)


def build_model(encoder_name="resnet34", encoder_weights="imagenet", classes=NUM_CLASSES):
    """Build the U-Net segmentation model with a ResNet encoder."""
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=classes,
    )


def rgb_to_mask(rgb_mask):
    """Convert an (H, W, 3) RGB comma10k mask into an (H, W) class-ID grid."""
    h, w, _ = rgb_mask.shape
    # Default rare edge pixels to class 2 (Undrivable)
    class_mask = np.full((h, w), 2, dtype=np.int64)
    for rgb, class_id in COLOR_MAP.items():
        class_mask[np.all(rgb_mask == rgb, axis=-1)] = class_id
    return class_mask


def preprocess_frame(frame_rgb, img_size=IMG_SIZE):
    """Resize an RGB image and convert it to a normalized float32 CHW tensor."""
    resized = cv2.resize(frame_rgb, img_size, interpolation=cv2.INTER_LINEAR)
    chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(chw)


def overlay_mask(frame_rgb, pred_mask, alpha=0.45):
    """Upsample a predicted class mask with INTER_NEAREST and blend over the RGB frame."""
    h, w = frame_rgb.shape[:2]
    if pred_mask.shape[:2] != (h, w):
        pred_mask = cv2.resize(pred_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    mask_colored = PALETTE[pred_mask]
    return ((1.0 - alpha) * frame_rgb + alpha * mask_colored).astype(np.uint8)

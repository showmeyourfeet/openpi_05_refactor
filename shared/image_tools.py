"""Image resize utilities. PyTorch and numpy implementations only (no JAX)."""

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """PyTorch version of resize_with_pad. Resizes an image to a target height and width without distortion
    by padding with black. If the image is float32, it must be in the range [-1, 1].

    Args:
        images: Tensor of shape [*b, h, w, c] or [*b, c, h, w]
        height: Target height
        width: Target width
        mode: Interpolation mode ('bilinear', 'nearest', etc.)

    Returns:
        Resized and padded tensor with same shape format as input
    """
    # Check if input is in channels-last format [*b, h, w, c] or channels-first [*b, c, h, w]
    if images.shape[-1] <= 4:  # Assume channels-last format
        channels_last = True
        # Convert to channels-first for torch operations
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension
        images = images.permute(0, 3, 1, 2)  # [b, h, w, c] -> [b, c, h, w]
    else:
        channels_last = False
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension

    batch_size, channels, cur_height, cur_width = images.shape

    # Calculate resize ratio
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # Resize
    resized_images = F.interpolate(
        images, size=(resized_height, resized_width), mode=mode, align_corners=False if mode == "bilinear" else None
    )

    # Handle dtype-specific clipping
    if images.dtype == torch.uint8:
        resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized_images = resized_images.clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # Calculate padding
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    # Pad
    constant_value = 0 if images.dtype == torch.uint8 else -1.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),  # left, right, top, bottom
        mode="constant",
        value=constant_value,
    )

    # Convert back to original format if needed
    if channels_last:
        padded_images = padded_images.permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]
        if batch_size == 1 and images.shape[0] == 1:
            padded_images = padded_images.squeeze(0)  # Remove batch dimension if it was added

    return padded_images


def resize_with_pad_numpy(
    image: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Numpy/PIL version of resize_with_pad for use in data transforms (where data is numpy).

    Resizes an image to a target height and width without distortion by padding with black/zeros.
    Supports uint8 images [0, 255] and float32 images [-1, 1].

    Args:
        image: Array of shape [h, w, c] (single image, channels-last)
        height: Target height
        width: Target width

    Returns:
        Resized and padded array of shape [height, width, c]
    """
    cur_height, cur_width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1

    # Calculate resize ratio
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # Resize using PIL
    is_float = image.dtype == np.float32
    if is_float:
        # Convert from [-1, 1] to [0, 255] for PIL resize
        img_uint8 = ((image + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    else:
        img_uint8 = image

    pil_img = Image.fromarray(img_uint8)
    pil_resized = pil_img.resize((resized_width, resized_height), Image.BILINEAR)
    resized = np.array(pil_resized)

    if is_float:
        # Convert back to [-1, 1]
        resized = resized.astype(np.float32) / 127.5 - 1.0

    # Calculate padding
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    # Pad
    if is_float:
        constant_value = -1.0
    else:
        constant_value = 0

    if resized.ndim == 3:
        padded = np.pad(
            resized,
            ((pad_h0, pad_h1), (pad_w0, pad_w1), (0, 0)),
            mode="constant",
            constant_values=constant_value,
        )
    else:
        padded = np.pad(
            resized,
            ((pad_h0, pad_h1), (pad_w0, pad_w1)),
            mode="constant",
            constant_values=constant_value,
        )

    return padded

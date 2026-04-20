"""Data transforms for G1D dual-arm robot.

Robot spec:
- Dual arm, 7 DOF per arm + 1 gripper per arm = 16 dims total
- State layout: [left_arm(7), right_arm(7), left_hand(1), right_hand(1)]
- Action layout: same as state
- 3 cameras: head_image, left_wrist_image, right_wrist_image

Migrated from src/openpi/policies/g1d_policy.py with ModelType reference removed.
"""

import dataclasses

import einops
import numpy as np

from data import transforms


@dataclasses.dataclass(frozen=True)
class G1DInputs(transforms.DataTransformFn):
    """Maps G1D robot data to the unified model input format.

    Expected inputs (from LeRobot dataset after repack):
    - images: dict with head_image, left_wrist_image, right_wrist_image
    - state: float32[16]
    - actions: float32[action_horizon, 16] (training only)
    - prompt: str (optional)
    """

    def __call__(self, data: dict) -> dict:
        # Parse images - LeRobot returns [C, H, W] tensors
        head_image = _to_hwc_uint8(data["images"]["head_image"])
        left_wrist_image = _to_hwc_uint8(data["images"]["left_wrist_image"])
        right_wrist_image = _to_hwc_uint8(data["images"]["right_wrist_image"])

        state = np.asarray(data["state"], dtype=np.float32)

        result = {
            "image": {
                "base_0_rgb": head_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
            "state": state,
        }

        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "prompt" in data:
            result["prompt"] = data["prompt"]

        return result


@dataclasses.dataclass(frozen=True)
class G1DOutputs(transforms.DataTransformFn):
    """Maps model output actions back to G1D robot action space."""

    def __call__(self, data: dict) -> dict:
        # Trim padded dimensions, keep only the first 16 dims
        return {"actions": np.asarray(data["actions"][:, :16])}


def _to_hwc_uint8(img: np.ndarray) -> np.ndarray:
    """Convert image to HWC uint8 format."""
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * np.clip(img, 0, 1)).astype(np.uint8)
    # If [C, H, W], convert to [H, W, C]
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = einops.rearrange(img, "c h w -> h w c")
    return img

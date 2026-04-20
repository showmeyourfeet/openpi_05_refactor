"""Compute normalization statistics for pi05_g1d_configuration_task config.

Usage:
    cd /your/path/to/openpi_05_refactor
    HF_LEROBOT_HOME=/your/path/to/datasets \
    uv run python compute_norm_stats.py

This will compute norm stats and save to the assets directory, then compare with the existing stats.
"""

import numpy as np
import tqdm

from data import transforms as _transforms
from shared import normalize
from training import config as _config
from training import data_loader as _data_loader


class RemoveStrings(_transforms.DataTransformFn):
    """Remove string values from dict since they can't be stacked into arrays."""
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


def main():
    config = _config.get_config("pi05_g1d_configuration_task")
    data_config = config.data.create(config.assets_dirs, config.model)

    # Create dataset with repack + data transforms only (no normalization, no model transforms)
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
    )

    batch_size = 32
    num_batches = len(dataset) // batch_size

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        shuffle=False,
        num_batches=num_batches,
        num_workers=2,
        seed=42,
    )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    print(f"Computing norm stats over {len(dataset)} frames ({num_batches} batches)...")
    for batch in tqdm.tqdm(loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: s.get_statistics() for key, s in stats.items()}

    # Post-processing: for constant dimensions (std=0), set std=1, q01=-1, q99=1
    # to avoid division by zero during quantile normalization.
    # This typically happens for unused joints (e.g. left gripper dim 14 when not in use).
    for key, ns in norm_stats.items():
        zero_std_mask = ns.std < 1e-8
        if np.any(zero_std_mask):
            dims = np.where(zero_std_mask)[0]
            print(f"  [{key}] Constant dimensions detected at indices {dims.tolist()}, patching stats")
            ns.std[zero_std_mask] = 1.0
            if ns.q01 is not None:
                ns.q01[zero_std_mask] = -1.0
            if ns.q99 is not None:
                ns.q99[zero_std_mask] = 1.0

    # Save to assets directory
    output_path = config.assets_dirs / (data_config.asset_id or "g1d")
    print(f"\nWriting new stats to: {output_path}")
    normalize.save(output_path, norm_stats)

    # Compare with existing stats
    old_stats_path = "/your/path/to/openpi_05_refactor/assets/configuration/g1d"
    print(f"\nComparing with existing stats at: {old_stats_path}")
    try:
        old_norm_stats = normalize.load(old_stats_path)
        
        all_close = True
        for key in keys:
            if key not in old_norm_stats:
                print(f"  [{key}] NOT FOUND in old stats")
                all_close = False
                continue
            
            new = norm_stats[key]
            old = old_norm_stats[key]
            
            mean_close = np.allclose(new.mean, old.mean, atol=1e-5)
            std_close = np.allclose(new.std, old.std, atol=1e-5)
            
            q01_close = True
            q99_close = True
            if new.q01 is not None and old.q01 is not None:
                q01_close = np.allclose(new.q01, old.q01, atol=1e-3)
                q99_close = np.allclose(new.q99, old.q99, atol=1e-3)
            
            status = "✓" if (mean_close and std_close and q01_close and q99_close) else "✗"
            print(f"  [{key}] {status}")
            print(f"    mean close: {mean_close} (max diff: {np.max(np.abs(new.mean - old.mean)):.6f})")
            print(f"    std  close: {std_close} (max diff: {np.max(np.abs(new.std - old.std)):.6f})")
            if new.q01 is not None and old.q01 is not None:
                print(f"    q01  close: {q01_close} (max diff: {np.max(np.abs(new.q01 - old.q01)):.6f})")
                print(f"    q99  close: {q99_close} (max diff: {np.max(np.abs(new.q99 - old.q99)):.6f})")
            
            if not (mean_close and std_close and q01_close and q99_close):
                all_close = False
        
        if all_close:
            print("\n✓ All stats match! Data pipeline is working correctly.")
        else:
            print("\n✗ Some stats differ. Check the differences above.")
            print("  (Small differences in quantiles are expected due to histogram binning)")
    
    except FileNotFoundError:
        print("  Old stats file not found, skipping comparison.")


if __name__ == "__main__":
    main()

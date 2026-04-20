"""Merge a trainable-params delta checkpoint with the base model into a full model.

Usage:
    cd /your/path/to/openpi_05_refactor
    uv run python merge_checkpoint.py \
        --base /your/path/to/pi05_base \
        --delta /your/path/to/ckpts/pi05_g1d_configuration_task/first_run/2000 \
        --output /your/path/to/ckpts/pi05_g1d_configuration_task/first_run/2000_merged

If --delta points to a directory with model.safetensors (already full), it just copies it.
If --delta points to a directory with trainable_params.safetensors, it merges with base.
"""

import argparse
import pathlib
import shutil

import safetensors.torch


def main():
    parser = argparse.ArgumentParser(description="Merge delta checkpoint with base model")
    parser.add_argument("--base", required=True, help="Path to base model directory (with model.safetensors)")
    parser.add_argument("--delta", required=True, help="Path to delta checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory for merged model")
    args = parser.parse_args()

    base_dir = pathlib.Path(args.base)
    delta_dir = pathlib.Path(args.delta)
    output_dir = pathlib.Path(args.output)

    delta_path = delta_dir / "trainable_params.safetensors"
    full_path = delta_dir / "model.safetensors"

    if full_path.exists() and not delta_path.exists():
        print(f"Checkpoint already has full model, copying to {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(full_path, output_dir / "model.safetensors")
    elif delta_path.exists():
        base_path = base_dir / "model.safetensors"
        if not base_path.exists():
            raise FileNotFoundError(f"Base model not found at {base_path}")

        print(f"Loading base model from {base_path}...")
        base_sd = safetensors.torch.load_file(str(base_path), device="cpu")

        print(f"Loading delta params from {delta_path}...")
        delta_sd = safetensors.torch.load_file(str(delta_path), device="cpu")

        print(f"Merging {len(delta_sd)} trainable params into {len(base_sd)} base params...")
        base_sd.update(delta_sd)

        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving merged model to {output_dir / 'model.safetensors'}...")
        safetensors.torch.save_file(base_sd, output_dir / "model.safetensors")
    else:
        raise FileNotFoundError(f"No checkpoint found in {delta_dir}")

    # Copy metadata and assets if present
    for name in ["metadata.pt", "assets"]:
        src = delta_dir / name
        dst = output_dir / name
        if src.exists():
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)

    print("Done!")


if __name__ == "__main__":
    main()

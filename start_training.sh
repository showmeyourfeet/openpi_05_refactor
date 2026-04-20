#!/bin/bash
# Run from: /your/path/to/openpi_05_refactor
HF_LEROBOT_HOME=/your/path/to/datasets \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
uv run torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    train.py pi05_g1d_configuration_task \
    --exp_name first_run

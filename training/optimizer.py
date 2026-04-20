"""Optimizer and LR schedule configuration dataclasses.

These are pure config holders — actual optimizer creation happens in train.py using PyTorch.
No JAX/optax dependencies.
"""

import dataclasses


@dataclasses.dataclass(frozen=True)
class CosineDecaySchedule:
    """Cosine decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 2.5e-5
    decay_steps: int = 30_000
    decay_lr: float = 2.5e-6


@dataclasses.dataclass(frozen=True)
class AdamW:
    """AdamW optimizer config."""

    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

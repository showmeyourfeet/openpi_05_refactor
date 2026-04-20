"""Pi05 model configuration."""

import dataclasses

from models import gemma as _gemma


@dataclasses.dataclass(frozen=True)
class Pi05Config:
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 200
    discrete_state_input: bool = True
    pytorch_compile_mode: str | None = "max-autotune"

    def __post_init__(self):
        if self.pytorch_compile_mode is not None:
            assert self.pytorch_compile_mode in [
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ]

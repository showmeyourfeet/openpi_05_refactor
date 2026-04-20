"""Simplified weight loaders for PyTorch training.

Only NoOpWeightLoader is retained. PyTorch training loads weights directly
via safetensors.torch.load_model in train.py.
"""

import dataclasses
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: Any) -> Any:
        """Loads the model weights."""


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: Any) -> Any:
        return params

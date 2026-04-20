"""Training configuration for Pi05 G1D.

Only the pi05_g1d_configuration_task config is registered.
All non-G1D-pi05 configs, JAX/Flax dependencies, and wandb references are removed.
"""

import abc
import dataclasses
import difflib
import logging
import pathlib
from collections.abc import Sequence
from typing import Protocol

from typing_extensions import override
import tyro

from data import g1d_policy
from data import transforms as _transforms
from models import pi05_config
from shared import download as _download
from shared import normalize as _normalize
from shared import tokenizer
from training import optimizer as _optimizer


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) for the data pipeline."""

    # Assets directory. If not provided, the config assets_dirs will be used.
    assets_dir: str | None = None
    # Asset id. If not provided, the repo id will be used.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms applied before normalization.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms applied after normalization.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization.
    use_quantile_norm: bool = False

    # Names of keys used by the data loader to generate the action sequence.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False


class GroupFactory(Protocol):
    def __call__(self, model_config: pi05_config.Pi05Config) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for Pi05."""

    # If provided, will determine the default prompt used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: pi05_config.Pi05Config) -> _transforms.Group:
        return _transforms.Group(
            inputs=[
                _transforms.InjectDefaultPrompt(self.default_prompt),
                _transforms.ResizeImages(224, 224),
                _transforms.TokenizePrompt(
                    tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                    discrete_state_input=model_config.discrete_state_input,
                ),
                _transforms.PadStatesAndActions(model_config.action_dim),
            ],
        )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: pi05_config.Pi05Config) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: pi05_config.Pi05Config) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(assets_dirs, asset_id),
            use_quantile_norm=True,
        )

    def _load_norm_stats(
        self, assets_dir: pathlib.Path, asset_id: str | None
    ) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: pi05_config.Pi05Config) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )



@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name.
    exp_name: str = tyro.MISSING

    # Model config.
    model: pi05_config.Pi05Config = dataclasses.field(default_factory=pi05_config.Pi05Config)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # If set, only parameters whose name contains one of these substrings will be trained.
    # All other parameters will be frozen.
    pytorch_trainable_patterns: tuple[str, ...] | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: str = "bfloat16"

    lr_schedule: _optimizer.CosineDecaySchedule = dataclasses.field(
        default_factory=_optimizer.CosineDecaySchedule
    )
    optimizer: _optimizer.AdamW = dataclasses.field(default_factory=_optimizer.AdamW)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=lambda: SimpleDataConfig())

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "/your/path/to/openpi_05_refactor/assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "/your/path/to/openpi_05_refactor/ckpts"

    # Random seed.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers for the data loader.
    num_workers: int = 2
    # Number of train steps.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# Only the G1D pi05 config is registered.
_CONFIGS = [
    TrainConfig(
        name="pi05_g1d_configuration_task",
        model=pi05_config.Pi05Config(
            action_dim=32,
            action_horizon=50,
        ),
        data=SimpleDataConfig(
            repo_id="configuration/lerobot_datasets",
            assets=AssetsConfig(asset_id="g1d"),
            data_transforms=lambda model_config: _transforms.Group(
                inputs=[g1d_policy.G1DInputs()],
                outputs=[g1d_policy.G1DOutputs()],
            ).push(
                # Joint angles to delta, grippers stay absolute.
                # Layout: left_arm(7) + right_arm(7) + left_hand(1) + right_hand(1)
                inputs=[_transforms.DeltaActions(_transforms.make_bool_mask(7, -1, 7, -1))],
                outputs=[_transforms.AbsoluteActions(_transforms.make_bool_mask(7, -1, 7, -1))],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "head_image": "observation.images.head_image",
                                    "left_wrist_image": "observation.images.left_wrist_image",
                                    "right_wrist_image": "observation.images.right_wrist_image",
                                },
                                "state": "observation.state",
                                "actions": "action",
                                "prompt": "prompt",
                            }
                        )
                    ]
                ),
                action_sequence_keys=("action",),
            ),
        ),
        pytorch_weight_path="/your/path/to/pi05_base",
        pytorch_trainable_patterns=("gemma_expert", "action_in_proj", "action_out_proj", "time_mlp"),
        checkpoint_base_dir="/your/path/to/openpi_05_refactor/ckpts",
        batch_size=96,
        num_train_steps=20_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2e-5,
            decay_steps=10_000,
            decay_lr=2e-6,
        ),
        save_interval=500,
        keep_period=2_000,
    ),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]

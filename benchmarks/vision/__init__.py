"""Vision SSL training (ImageNette / Galaxy10 DECaLS) and frozen readout forensics."""

from .data import (
    BatchedGPUVisionAug,
    RamCachedImageFolderDataset,
    SyntheticVisionDataset,
    VisionAugConfig,
    build_crop_only_multicrop_transform,
    build_eval_transform,
    build_multicrop_transform,
    ensure_vision_dataset,
)
from .forensics import run_vision_readout_forensics
from .model import (
    VisionJEPAEncoder,
    build_vision_encoder,
    load_encoder_safetensors,
    save_encoder_safetensors,
)
from .train_and_eval import run_vision_benchmark

__all__ = [
    "BatchedGPUVisionAug",
    "RamCachedImageFolderDataset",
    "SyntheticVisionDataset",
    "VisionAugConfig",
    "VisionJEPAEncoder",
    "build_crop_only_multicrop_transform",
    "build_eval_transform",
    "build_multicrop_transform",
    "build_vision_encoder",
    "ensure_vision_dataset",
    "load_encoder_safetensors",
    "run_vision_benchmark",
    "run_vision_readout_forensics",
    "save_encoder_safetensors",
]

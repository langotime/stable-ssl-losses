"""Multi-view Text SSL benchmark (warm-start BERT-base & from-scratch BERT-small)."""

from .evaluate import evaluate_crossmodal_r10, evaluate_pure_text
from .model import (
    HistoricalHalfRangeSIGRegLoss,
    TextJEPAEncoder,
    TextModelConfig,
    build_text_encoder,
)
from .train_and_eval import run_text_benchmark

__all__ = [
    "HistoricalHalfRangeSIGRegLoss",
    "TextJEPAEncoder",
    "TextModelConfig",
    "build_text_encoder",
    "evaluate_crossmodal_r10",
    "evaluate_pure_text",
    "run_text_benchmark",
]

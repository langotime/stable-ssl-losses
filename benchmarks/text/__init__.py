"""Multi-view Text SSL benchmark (warm-start BERT-base & from-scratch BERT-small)."""

from .evaluate import evaluate_crossmodal_r10, evaluate_pure_text

__all__ = [
    "HistoricalHalfRangeSIGRegLoss",
    "TextJEPAEncoder",
    "TextModelConfig",
    "build_text_encoder",
    "evaluate_crossmodal_r10",
    "evaluate_pure_text",
    "run_text_benchmark",
]


def __getattr__(name: str) -> object:
    """Keep CPU replay independent from the training stack."""
    if name == "run_text_benchmark":
        from .train_and_eval import run_text_benchmark

        return run_text_benchmark
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(name)

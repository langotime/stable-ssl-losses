"""Runtime seeding, precision auditing, batch-semantics guards, and geometry metrics.

All ``torch`` imports are strictly lazy so lightweight CPU-only embedding analysis
(``pip install --group analysis``) works without PyTorch installed.
"""

from __future__ import annotations

import math
import platform
import random
import sys
from typing import Any

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs deterministically."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except ImportError:
        pass


def assert_no_grad_accum_trap(grad_accum_steps: int, *, allow_mismatch: bool = False) -> None:
    """Guard against silently altering SSL batch statistics via gradient accumulation.

    Anti-collapse objectives (MMSE-LW, Log-Det SNR, CC-PR, SIGReg, VISReg, Shared
    Gaussianization) compute batch-level covariances, U-statistics, or order statistics
    per forward call. Splitting a batch via gradient accumulation changes the effective
    batch size seen by the loss and can trigger small-batch degeneracy or shift optimal
    hyperparameters. Use activation checkpointing instead on memory-constrained GPUs.
    """
    if int(grad_accum_steps) > 1 and not allow_mismatch:
        raise ValueError(
            f"grad_accum_steps={grad_accum_steps} > 1 changes the batch statistics seen by "
            "anti-collapse SSL losses and invalidates direct benchmark comparison. "
            "On 24 GB GPUs, keep grad_accum_steps=1 and pass --activation-checkpointing instead "
            "(or explicitly pass --allow-grad-accum-mismatch to run a different batch regime)."
        )


def collect_environment_metadata(*, use_bf16: bool = False, allow_tf32: bool | None = None) -> dict[str, Any]:
    """Record exact software, hardware, and precision flags alongside every benchmark run."""
    meta: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "use_bf16_autocast": bool(use_bf16),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda_available"] = bool(torch.cuda.is_available())
        meta["allow_tf32_matmul"] = (
            bool(torch.backends.cuda.matmul.allow_tf32) if allow_tf32 is None else bool(allow_tf32)
        )
        meta["allow_tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            meta["cuda_version"] = torch.version.cuda
    except ImportError:
        meta["torch"] = None
        meta["cuda_available"] = False

    for pkg in ("numpy", "safetensors", "huggingface_hub", "timm", "torchvision", "transformers", "datasets", "sklearn"):
        try:
            mod = __import__(pkg)
            meta[f"pkg_{pkg}"] = getattr(mod, "__version__", "installed")
        except ImportError:
            meta[f"pkg_{pkg}"] = None
    return meta


def compute_rankme_and_pr(features: np.ndarray) -> dict[str, float]:
    """Compute RankMe and centered Participation Ratio (PR_c) in float64."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >= 2 rows, got {x.shape}")

    s = np.linalg.svd(x, full_matrices=False, compute_uv=False)
    s_sum = float(s.sum())
    if s_sum <= 1e-12:
        rankme = 0.0
    else:
        p = s / s_sum
        p = p[p > 1e-12]
        rankme = float(math.exp(-float(np.sum(p * np.log(p)))))

    xc = x - x.mean(axis=0, keepdims=True)
    sc = np.linalg.svd(xc, full_matrices=False, compute_uv=False)
    sc_sum = float(sc.sum())
    if sc_sum <= 1e-12:
        rankme_c = 0.0
    else:
        pc = sc / sc_sum
        pc = pc[pc > 1e-12]
        rankme_c = float(math.exp(-float(np.sum(pc * np.log(pc)))))
    eig = sc**2
    e_sum = float(eig.sum())
    e_sq = float(np.sum(eig**2))
    pr_c = float((e_sum**2) / e_sq) if e_sq > 1e-24 else 0.0
    anisotropy = float(eig[0] / e_sum) if e_sum > 1e-24 else 1.0
    return {
        "rankme": rankme,
        "rankme_c": rankme_c,
        "pr_c": pr_c,
        "top_eig_anisotropy": anisotropy,
    }


def paired_bootstrap_diff_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(scores_a - scores_b) conditional on checkpoints."""
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty paired score arrays: {a.shape} vs {b.shape}")
    diff = a - b
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diff.size, size=(int(n_resamples), diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "n_items": int(diff.size),
        "n_resamples": int(n_resamples),
    }

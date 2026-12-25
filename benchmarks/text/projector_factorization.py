"""Stage 2 clean full-1000-step projector factorizations (H3a #51, H3b #52, H4a #53, H4b #54).

Architecture cleanly decouples GPU training + compact FP16 feature extraction (`train`) from
offline 100% CPU statistical analysis (`eval`), eliminating idle GPU time during SVD/CV and
enabling full paired 256-block bootstrap CIs over all endpoints and directions.

Key Panel Review #2 invariants:
  - Strictly 0 TS-text pairs in neural training; Dataset v2 `test` is NEVER deserialized.
  - `OrthonormalRandomProjection` uses unscaled nested orthonormal columns `W = Q[:, :D_out]`
    (`W^T W = I_{D_out}`, `scale = 1.0`) from one 768x768 Haar orthogonal matrix per seed,
    preserving exact per-coordinate variance across all `D_out` and eliminating subspace noise.
  - `SIGReg` uses `n_global=None` (matching `MMSE-LW` all-8-view pooling) with batch-matched
    effective ratio `lamb * B / (1 - lamb)` across B=64 and B=128.
  - Uniform `bias=False` and identical initial linear weights across the 2x3 MLP factorial;
    CPU-isolated head initialization + explicit encoder seed reset so dropout streams match.
  - Non-finite loss/grad guard prevents NaN corruption; job-specific atomic resume checkpoint
    saves CPU/CUDA RNG states, criterion state, and cumulative wall time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import Tensor, nn

from benchmarks.common.runtime import compute_rankme_and_pr
from losses import (
    BlockL2Projector,
    SemiOrthogonalOutMLP,
    ShieldedResidualIsometricHead,
    SimplicialHellingerProjector,
    build_loss,
    build_projector,
    compute_simplicial_diagnostics,
    design_projector,
)
from losses.projector_design import _build_matched_trunk

from .constructor_gallery import fresh_stage2_gallery, gallery_sha256
from .evaluate import _l2_normalize
from .projector_constructor_audit import (
    BERT_SWEEP_LAYERS,
    MODEL_ID,
    MODEL_REV,
    _apply_head,
    _atomic_save_pt,
    _atomic_write_json,
    _check_disk_guard,
    _CLSWrapper,
    _encode_texts,
    _evaluate_cross_modal_pair,
    _strip_private,
    apply_center_only,
    apply_centered_ridge,
    apply_zca,
    centered_trace_gram,
    compute_catch22_fft_features,
    compute_random_init_ts_features,
    fit_center_only,
    fit_centered_cv_ridge,
    fit_zca_ledoit_wolf,
    load_dataset_no_test,
    mutual_knn,
    score_hard_gallery_directional,
    score_val_one_factor_foils,
    standardize_fit_val,
    stratified_block_bootstrap,
    unbiased_cka,
    verify_gallery_foils,
)
from .train_and_eval import _sample_cropped_token_views

TRAIN_DEFAULTS = {
    "backbone_lr": 3e-5,
    "head_lr": 3e-4,
    "weight_decay": 1e-2,
    "warmup_steps": 100,
    "n_views": 8,
    "n_global": 2,
    "gscale": (0.5, 1.0),
    "lscale": (0.15, 0.5),
    "mask_ratio": 0.15,
    "max_length": 128,
}
STAGE2_SCHEMA_VERSION = "stage2-v2-reconciled"


class OrthonormalRandomProjection(nn.Module):
    """Unscaled nested orthonormal columns W = Q[:, :d_out] (W^T W = I_{d_out}, scale = 1.0).

    Draws one deterministic d_in x d_in Haar orthogonal matrix per seed and slices its first
    `d_out` columns. Preserves per-coordinate variance for isotropic inputs (Cov(xW) = W^T Cov(x) W)
    and eliminates independent subspace-draw variance across `d_out`.
    """

    def __init__(self, d_in: int, d_out: int, seed: int) -> None:
        super().__init__()
        if d_out <= 0 or d_out > d_in:
            raise ValueError(f"Expected 1 <= d_out <= d_in, got d_out={d_out}, d_in={d_in}")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn(d_in, d_in, generator=gen, dtype=torch.float64)
        q, r = torch.linalg.qr(a, mode="complete")
        signs = torch.sign(torch.diag(r))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = q * signs.unsqueeze(0)
        self.register_buffer("weight", q[:, :d_out].contiguous().to(torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight


class OrthonormalRandomProjectionScaled(OrthonormalRandomProjection):
    """Fixed Haar orthogonal projection multiplied by a single learned positive scalar gain."""

    def __init__(self, d_in: int, d_out: int, seed: int) -> None:
        super().__init__(d_in, d_out, seed=seed)
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.weight) * torch.exp(self.log_scale)


class OrthonormalDropDirectionProjection(nn.Module):
    """Fixed (d_in x (d_in - 1)) orthonormal basis of the orthogonal complement of `null_dir`."""

    def __init__(self, d_in: int, null_dir: Tensor, seed: int) -> None:
        super().__init__()
        v = null_dir.detach().to(dtype=torch.float64).reshape(-1)
        if v.numel() != d_in:
            raise ValueError(f"Expected null_dir length {d_in}, got {v.numel()}")
        v = v / v.norm().clamp_min(1e-12)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn(d_in, d_in, generator=gen, dtype=torch.float64)
        a[:, 0] = v
        q, r = torch.linalg.qr(a, mode="complete")
        signs = torch.sign(torch.diag(r))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = q * signs.unsqueeze(0)
        # Drop column 0 (aligned with null_dir); remaining d_in - 1 columns span v^\perp
        self.register_buffer("weight", q[:, 1:].contiguous().to(torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight


def _init_linear_with_generator(
    in_dim: int, out_dim: int, *, bias: bool, gen: torch.Generator
) -> nn.Linear:
    with torch.random.fork_rng(devices=[]):
        layer = nn.Linear(in_dim, out_dim, bias=bias)
    bound = 1.0 / math.sqrt(float(in_dim))
    with torch.no_grad():
        layer.weight.copy_(
            torch.empty((out_dim, in_dim), dtype=torch.float32).uniform_(-bound, bound, generator=gen)
        )
        if bias and layer.bias is not None:
            layer.bias.copy_(
                torch.empty((out_dim,), dtype=torch.float32).uniform_(-bound, bound, generator=gen)
            )
    return layer


def build_stage2_head(
    head_spec: str,
    d_in: int,
    d_out: int,
    seed: int,
    *,
    ln_null_dir: Tensor | None = None,
    hidden_dim_override: int | None = None,
) -> nn.Module:
    """Build exact Stage 2 head using CPU-only Generator (zero perturbation to global/CUDA RNG).

    All 1-hidden-layer 2x3 factorial arms share identical hidden linear weight initialization and
    uniform `bias=False` on hidden linear layers so normalization is never confounded with bias.
    """
    if head_spec == "rand_orth":
        return OrthonormalRandomProjection(d_in, d_out, seed=seed + 17000)
    if head_spec == "rand_orth_scalar":
        return OrthonormalRandomProjectionScaled(d_in, d_out, seed=seed + 17000)
    if head_spec == "rand_orth_drop_ln":
        if d_out != d_in - 1:
            raise ValueError(f"rand_orth_drop_ln requires d_out == d_in - 1, got {d_out} vs {d_in}")
        v = ln_null_dir if ln_null_dir is not None else torch.ones(d_in, dtype=torch.float32)
        return OrthonormalDropDirectionProjection(d_in, v, seed=seed + 17000)
    if head_spec == "identity":
        return nn.Identity()
    if head_spec.startswith("res_iso_"):
        # Formats: res_iso_rho0, res_iso_rho025, res_iso_rho05, res_iso_frozenP_rho05
        trainable_p = "frozenP" not in head_spec
        rho_tok = head_spec.split("_rho")[-1]
        rho_map = {"0": 0.0, "01": 0.1, "025": 0.25, "05": 0.5, "10": 1.0}
        if rho_tok not in rho_map:
            raise ValueError(f"Unknown rho token {rho_tok!r} in {head_spec!r}")
        hidden_dim = int(hidden_dim_override) if hidden_dim_override is not None else (2048 if d_in >= 256 else 64)
        return ShieldedResidualIsometricHead(
            d_in,
            d_out,
            hidden_dim=hidden_dim,
            rho=rho_map[rho_tok],
            norm="batch",
            trainable_p=trainable_p,
            seed=seed + 17000,
        )
    if head_spec == "semi_orth_w2":
        hidden_dim = int(hidden_dim_override) if hidden_dim_override is not None else (2048 if d_in >= 256 else 64)
        return SemiOrthogonalOutMLP(d_in, hidden_dim, d_out, norm="batch", seed=seed + 17000)
    if head_spec.startswith("sem_hellinger_tau") or head_spec == "sem_softmax_tau1" or head_spec == "block_l2":
        hidden_dim = int(hidden_dim_override) if hidden_dim_override is not None else (2048 if d_in >= 256 else 64)
        block_dim = 4 if d_out < 32 else 16
        if d_out % block_dim != 0:
            block_dim = 4
        num_blocks = d_out // block_dim
        if head_spec == "block_l2":
            return BlockL2Projector(
                d_in,
                num_blocks=num_blocks,
                block_dim=block_dim,
                hidden_dim=hidden_dim,
                n_hidden=1,
                norm="batch",
                activation="gelu",
                radius=1.0,
                seed=seed + 17000,
            )
        if head_spec == "sem_softmax_tau1":
            return SimplicialHellingerProjector(
                d_in,
                num_blocks=num_blocks,
                block_dim=block_dim,
                hidden_dim=hidden_dim,
                n_hidden=1,
                norm="batch",
                activation="gelu",
                tau=1.0,
                mode="softmax",
                seed=seed + 17000,
            )
        tau_map = {"tau05": 0.5, "tau1": 1.0, "tau2": 2.0}
        tau_tok = head_spec.split("sem_hellinger_")[-1]
        if tau_tok not in tau_map:
            raise ValueError(f"Unknown tau token in {head_spec!r}")
        return SimplicialHellingerProjector(
            d_in,
            num_blocks=num_blocks,
            block_dim=block_dim,
            hidden_dim=hidden_dim,
            n_hidden=1,
            norm="batch",
            activation="gelu",
            tau=tau_map[tau_tok],
            mode="hellinger",
            seed=seed + 17000,
        )
    if head_spec in ("matched_bn_mlp", "matched_none_mlp", "matched_wide_linear"):
        hidden_dim = int(hidden_dim_override) if hidden_dim_override is not None else (2048 if d_in >= 256 else 64)
        norm_k = "batch" if head_spec == "matched_bn_mlp" else "none"
        act_k = "none" if head_spec == "matched_wide_linear" else "gelu"
        trunk, _ = _build_matched_trunk(
            d_in,
            d_out,
            hidden_dim=hidden_dim,
            n_hidden=1,
            norm=norm_k,
            activation=act_k,
            seed=seed + 17000,
        )
        return trunk

    gen = torch.Generator(device="cpu").manual_seed(seed + 23000)
    if head_spec == "linear":
        return _init_linear_with_generator(d_in, d_out, bias=True, gen=gen)

    parts = head_spec.split("_")
    if parts[0] not in ("mlp1", "mlp2") or len(parts) != 3:
        raise ValueError(f"Unknown head_spec: {head_spec!r}")
    n_hidden = 1 if parts[0] == "mlp1" else 2
    norm_kind, act_kind = parts[1], parts[2]
    hidden_dim = (
        int(hidden_dim_override)
        if hidden_dim_override is not None
        else (2048 if d_in >= 256 else 64)
    )

    layers: list[nn.Module] = []
    cur = d_in
    for _ in range(n_hidden):
        # Uniform bias=False across ALL factorial cells; draw linear weights from deterministic CPU gen
        layers.append(_init_linear_with_generator(cur, hidden_dim, bias=False, gen=gen))
        if norm_kind == "ln":
            layers.append(nn.LayerNorm(hidden_dim))
        elif norm_kind == "bn":
            layers.append(nn.BatchNorm1d(hidden_dim))
        elif norm_kind != "none":
            raise ValueError(f"Unknown norm_kind: {norm_kind!r}")
        if act_kind == "gelu":
            layers.append(nn.GELU())
        elif act_kind != "none":
            raise ValueError(f"Unknown act_kind: {act_kind!r}")
        cur = hidden_dim
    layers.append(_init_linear_with_generator(cur, d_out, bias=True, gen=gen))
    return nn.Sequential(*layers)


def build_stage2_criterion(
    loss_name: str, batch_size: int, *, sigreg_lamb_b128: float = 0.05
) -> tuple[nn.Module, dict[str, Any]]:
    """Build loss criterion with matched all-view pooling (`n_global=None`) & batch-matched SIGReg lamb."""
    if loss_name == "mmse_lw":
        return build_loss("mmse_lw", shrink=True), {"loss_name": "mmse_lw", "shrink": True}
    if loss_name == "mmse_unshrunk":
        return build_loss("mmse_lw", shrink=False), {"loss_name": "mmse_lw", "shrink": False}
    if loss_name == "sigreg":
        ref_ratio = sigreg_lamb_b128 * 128.0 / (1.0 - sigreg_lamb_b128)
        lamb = ref_ratio / (float(batch_size) + ref_ratio)
        crit = build_loss("sigreg", lamb=lamb, num_slices=1024, n_global=None)
        return crit, {
            "loss_name": "sigreg",
            "lamb": round(lamb, 6),
            "sigreg_lamb_b128": sigreg_lamb_b128,
            "effective_batch_ratio": round(ref_ratio, 6),
            "n_global": None,
        }
    raise ValueError(f"Unsupported Stage 2 loss_name: {loss_name!r}")


def stage2_canary_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """4-run SIGReg lambda calibration + GPU timing canary (~18 min on Spot H100)."""
    if smoke:
        return [
            {"id": "canary-s74-sigreg-l0p05-bn", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": 0.05, "batch": 8, "d_out": 16, "head": "mlp1_bn_gelu", "steps": 2},
            {"id": "canary-s74-sigreg-l0p20-orth", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": 0.20, "batch": 8, "d_out": 16, "head": "rand_orth", "steps": 2},
        ]
    jobs: list[dict[str, Any]] = []
    for lamb in (0.05, 0.20):
        tag = f"l{str(lamb).replace('.', 'p')}"
        for head in ("mlp1_bn_gelu", "rand_orth"):
            jobs.append({
                "id": f"canary-s74-sigreg-{tag}-{head}",
                "seed": 74,
                "loss": "sigreg",
                "sigreg_lamb_b128": lamb,
                "batch": 128,
                "d_out": 256,
                "head": head,
                "steps": 1000,
            })
    return jobs


def stage2_dim_batch_jobs(
    smoke: bool = False, *, sigreg_lamb_b128: float = 0.05
) -> list[dict[str, Any]]:
    """H3a / H3b D_out x Batch x Loss grid with matched independent cosine schedules."""
    if smoke:
        return [
            {"id": "smoke-s74-mmse_lw-b8-d16", "seed": 74, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 16, "head": "rand_orth", "steps": 2},
            {"id": "smoke-s74-sigreg-b8-d16", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 16, "head": "rand_orth", "steps": 2},
        ]
    jobs: list[dict[str, Any]] = []
    for seed in (74, 75):
        # 1. Matched-steps (1000 steps) across B=64 and B=128
        for batch in (64, 128):
            for d_out in (32, 63, 96, 127, 256, 512, 768):
                jobs.append({
                    "id": f"s{seed}-mmse_lw-b{batch}-d{d_out}-1k",
                    "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                    "batch": batch, "d_out": d_out, "head": "rand_orth", "steps": 1000,
                })
            for d_out in (32, 63, 127, 256, 768):
                jobs.append({
                    "id": f"s{seed}-sigreg-b{batch}-d{d_out}-1k",
                    "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128,
                    "batch": batch, "d_out": d_out, "head": "rand_orth", "steps": 1000,
                })
        # 2. Equal-candidate matched-samples control (B=64 @ 2000 steps) for BOTH MMSE-LW & SIGReg
        for loss_name in ("mmse_lw", "sigreg"):
            for d_out in (32, 63, 127, 256, 768):
                jobs.append({
                    "id": f"s{seed}-{loss_name}-b64-d{d_out}-2k",
                    "seed": seed, "loss": loss_name, "sigreg_lamb_b128": sigreg_lamb_b128,
                    "batch": 64, "d_out": d_out, "head": "rand_orth", "steps": 2000,
                })
    # 3. Unshrunk MMSE positive control at B=64 crossing B(V-1)=448 singularity (D=63, 512, 768)
    for d_out in (63, 512, 768):
        jobs.append({
            "id": f"s74-mmse_unshrunk-b64-d{d_out}-1k",
            "seed": 74, "loss": "mmse_unshrunk", "sigreg_lamb_b128": sigreg_lamb_b128,
            "batch": 64, "d_out": d_out, "head": "rand_orth", "steps": 1000,
        })
    return jobs


def stage2_mlp_norm_jobs(
    smoke: bool = False, *, sigreg_lamb_b128: float = 0.05
) -> list[dict[str, Any]]:
    """H4a (3-seed 2x3 MLP factorial + depth) + H4b (3-seed Loss x Norm interaction)."""
    if smoke:
        return [
            {"id": "smoke-s74-mmse_lw-mlp1_ln_gelu", "seed": 74, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 16, "head": "mlp1_ln_gelu", "steps": 2},
            {"id": "smoke-s74-sigreg-mlp1_bn_gelu", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 16, "head": "mlp1_bn_gelu", "steps": 2},
        ]
    jobs: list[dict[str, Any]] = []
    h4a_heads = (
        "identity",
        "rand_orth",
        "linear",
        "mlp1_none_none",
        "mlp1_none_gelu",
        "mlp1_ln_none",
        "mlp1_bn_none",
        "mlp1_ln_gelu",
        "mlp1_bn_gelu",
        "mlp2_ln_gelu",
    )
    h4b_sigreg_heads = ("mlp1_none_gelu", "mlp1_ln_gelu", "mlp1_bn_gelu")
    for seed in (74, 75, 76):
        for head in h4a_heads:
            jobs.append({
                "id": f"s{seed}-mmse_lw-{head}",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": 128, "d_out": 768 if head == "identity" else 256,
                "head": head, "steps": 1000,
            })
        for head in h4b_sigreg_heads:
            jobs.append({
                "id": f"s{seed}-sigreg-{head}",
                "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": 128, "d_out": 256, "head": head, "steps": 1000,
            })
    return jobs


def stage2_sigreg_diag_jobs(
    smoke: bool = False, *, sigreg_lamb_b128: float = 0.05
) -> list[dict[str, Any]]:
    """Panel Review #3 surgical 3-arm SIGReg D=768 mechanism discriminator (B=128, 2 seeds).

    Separates norm-budget starvation (R^2 / D < 1) from the 1-D LayerNorm hyperplane defect
    (final_ln_rank <= d_enc - 1):
      - D=512 rand_orth (R^2/512 < 1, no rank defect)
      - D=767 rand_orth_drop_ln (removes 1/gamma LN null dir, keeps R^2/767 < 1)
      - D=768 rand_orth_scalar (unlocks norm budget via 1 learned scalar, keeps rank <= 767)
    """
    if smoke:
        return [
            {"id": "smoke-diag-d16-orth", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 16, "head": "rand_orth", "steps": 2},
            {"id": "smoke-diag-d31-dropln", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 31, "head": "rand_orth_drop_ln", "steps": 2},
            {"id": "smoke-diag-d32-scalar", "seed": 74, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 8, "d_out": 32, "head": "rand_orth_scalar", "steps": 2},
        ]
    jobs: list[dict[str, Any]] = []
    for seed in (74, 75):
        jobs.extend([
            {"id": f"s{seed}-sigreg-b128-d512-orth", "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 128, "d_out": 512, "head": "rand_orth", "steps": 1000},
            {"id": f"s{seed}-sigreg-b128-d767-dropln", "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 128, "d_out": 767, "head": "rand_orth_drop_ln", "steps": 1000},
            {"id": f"s{seed}-sigreg-b128-d768-scalar", "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128, "batch": 128, "d_out": 768, "head": "rand_orth_scalar", "steps": 1000},
        ])
    return jobs


def stage4_ood_bge_jobs(
    smoke: bool = False, *, sigreg_lamb_b128: float = 0.05
) -> list[dict[str, Any]]:
    """Stage 4 blind OOD test (#55) on untouched BAAI/bge-large-en-v1.5 (1024d, 24L, seeds 81, 82).

    Constructor arms invoke `losses.design_projector` + `losses.build_projector` directly with
    zero downstream tuning or retuning of `sigreg_lamb_b128` (frozen at Stage 2 value 0.05).
    """
    d_enc = 32 if smoke else 1024
    bsz = 8 if smoke else 128
    steps = 2 if smoke else 1000
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        jobs.extend([
            {
                "id": f"s{seed}-bge-mmse-ctor_in_mod_bn",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "ctor", "steps": steps,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "deployment_target": "in_modality", "allow_batch_mixing": True,
                },
            },
            {
                "id": f"s{seed}-bge-mmse-ctor_in_mod_priv",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "ctor", "steps": steps,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "deployment_target": "in_modality", "allow_batch_mixing": False,
                },
            },
            {
                "id": f"s{seed}-bge-mmse-ctor_prh_ridge",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "ctor", "steps": steps,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "deployment_target": "cross_modal_prh", "aligner": "ridge",
                    "preserve_encoder_geometry": True,
                },
            },
            {
                "id": f"s{seed}-bge-mmse-base_ln",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "mlp1_ln_gelu", "steps": steps,
            },
            {
                "id": f"s{seed}-bge-mmse-base_identity",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": d_enc, "head": "identity", "steps": steps,
            },
            {
                "id": f"s{seed}-bge-mmse-base_mlp2_ln",
                "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "mlp2_ln_gelu", "steps": steps,
            },
            {
                "id": f"s{seed}-bge-sigreg-ctor_bn",
                "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "ctor", "steps": steps,
                "ctor_kwargs": {
                    "loss": "sigreg", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "allow_batch_mixing": True,
                },
            },
            {
                "id": f"s{seed}-bge-sigreg-ctor_orth256",
                "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "ctor", "steps": steps,
                "ctor_kwargs": {
                    "loss": "sigreg", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "allow_batch_mixing": False,
                },
            },
            {
                "id": f"s{seed}-bge-sigreg-base_ln",
                "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": 16 if smoke else 256, "head": "mlp1_ln_gelu", "steps": steps,
            },
            {
                "id": f"s{seed}-bge-sigreg-base_d1024",
                "seed": seed, "loss": "sigreg", "sigreg_lamb_b128": sigreg_lamb_b128,
                "batch": bsz, "d_out": d_enc, "head": "rand_orth", "steps": steps,
            },
        ])
    return jobs


def stage4_scratch_text384_jobs(
    smoke: bool = False, *, sigreg_lamb_b128: float = 0.05
) -> list[dict[str, Any]]:
    """Stage 4.2a blind regime shift: from-scratch 12L 384d BERT (random init, 2k steps, seeds 81, 82).

    At d_encoder=384 with capacity="compact", `design_projector` chooses d_out=192, hidden_dim=768.
    Baseline MLP comparators match hidden_dim=768 and d_out=192 to eliminate hidden-width confounds.
    """
    d_enc = 32 if smoke else 384
    d_out = 16 if smoke else 192
    h_dim = 64 if smoke else 768
    bsz = 8 if smoke else 128
    steps = 2 if smoke else 2000
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        common = {
            "seed": seed, "sigreg_lamb_b128": sigreg_lamb_b128, "batch": bsz, "steps": steps,
            "backbone_lr": 3e-4, "head_lr": 3e-4, "weight_decay": 5e-2, "warmup_steps": 200,
        }
        jobs.extend([
            {
                **common,
                "id": f"s{seed}-scr384-mmse-ctor_in_mod_bn",
                "loss": "mmse_lw", "d_out": d_out, "head": "ctor",
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "deployment_target": "in_modality", "allow_batch_mixing": True,
                    "capacity": "compact",
                },
            },
            {
                **common,
                "id": f"s{seed}-scr384-mmse-ctor_in_mod_priv",
                "loss": "mmse_lw", "d_out": d_out, "head": "ctor",
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "deployment_target": "in_modality", "allow_batch_mixing": False,
                    "capacity": "compact",
                },
            },
            {
                **common,
                "id": f"s{seed}-scr384-mmse-ctor_prh_ridge",
                "loss": "mmse_lw", "d_out": d_out, "head": "ctor",
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "deployment_target": "cross_modal_prh", "aligner": "ridge",
                    "preserve_encoder_geometry": True, "capacity": "compact",
                },
            },
            {
                **common,
                "id": f"s{seed}-scr384-mmse-base_ln",
                "loss": "mmse_lw", "d_out": d_out, "head": "mlp1_ln_gelu", "hidden_dim": h_dim,
            },
            {
                **common,
                "id": f"s{seed}-scr384-mmse-base_identity",
                "loss": "mmse_lw", "d_out": d_enc, "head": "identity",
            },
            {
                **common,
                "id": f"s{seed}-scr384-sigreg-ctor_bn",
                "loss": "sigreg", "d_out": d_out, "head": "ctor",
                "ctor_kwargs": {
                    "loss": "sigreg", "d_encoder": d_enc, "batch_size": bsz, "n_views": 8,
                    "allow_batch_mixing": True, "capacity": "compact",
                },
            },
            {
                **common,
                "id": f"s{seed}-scr384-sigreg-base_ln",
                "loss": "sigreg", "d_out": d_out, "head": "mlp1_ln_gelu", "hidden_dim": h_dim,
            },
            {
                **common,
                "id": f"s{seed}-scr384-sigreg-base_d384",
                "loss": "sigreg", "d_out": d_enc, "head": "rand_orth",
            },
        ])
    return jobs


def p1b_bge_jobs(smoke: bool = False, *, sigreg_lamb_b128: float = 0.05) -> list[dict[str, Any]]:
    """P1b-BGE (H9a/H9b): Shielded rho-controlled residual-isometric & semi-orthogonal W2 on BGE-large."""
    d_out = 16 if smoke else 256
    h_dim = 64 if smoke else 2048
    bsz = 8 if smoke else 128
    steps = 2 if smoke else 1000
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        common = {
            "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
            "batch": bsz, "d_out": d_out, "hidden_dim": h_dim, "steps": steps,
            "backbone_lr": 3e-5, "head_lr": 3e-4, "weight_decay": 1e-2, "warmup_steps": 100,
        }
        for arm_id, head_spec in [
            ("ctrl_wide_linear", "mlp1_none_none"),
            ("ctrl_bn_mlp", "mlp1_bn_gelu"),
            ("res_iso_rho0", "res_iso_rho0"),
            ("res_iso_rho025", "res_iso_rho025"),
            ("res_iso_rho05", "res_iso_rho05"),
            ("semi_orth_w2", "semi_orth_w2"),
        ]:
            jobs.append({**common, "id": f"s{seed}-p1b-bge-{arm_id}", "head": head_spec})
    return jobs


def p1b_scr384_jobs(smoke: bool = False, *, sigreg_lamb_b128: float = 0.05) -> list[dict[str, Any]]:
    """P1b-scr384 (H9a/H9b): Shielded rho-controlled residual-isometric & semi-orthogonal W2 on scratch 384d BERT.

    Matches exact Stage 4 scratch-384 optimization recipe: 2,000 steps, backbone_lr=3e-4,
    head_lr=3e-4, weight_decay=5e-2, warmup_steps=200, hidden_dim=768, d_out=192.
    """
    d_out = 16 if smoke else 192
    h_dim = 64 if smoke else 768
    bsz = 8 if smoke else 128
    steps = 2 if smoke else 2000
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        common = {
            "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
            "batch": bsz, "d_out": d_out, "hidden_dim": h_dim, "steps": steps,
            "backbone_lr": 3e-4, "head_lr": 3e-4, "weight_decay": 5e-2, "warmup_steps": 200,
        }
        for arm_id, head_spec in [
            ("ctrl_wide_linear", "mlp1_none_none"),
            ("ctrl_bn_mlp", "mlp1_bn_gelu"),
            ("res_iso_rho0", "res_iso_rho0"),
            ("res_iso_rho025", "res_iso_rho025"),
            ("res_iso_rho05", "res_iso_rho05"),
            ("semi_orth_w2", "semi_orth_w2"),
        ]:
            jobs.append({**common, "id": f"s{seed}-p1b-scr384-{arm_id}", "head": head_spec})
    return jobs


def fisher_rao_scr384_jobs(smoke: bool = False, *, sigreg_lamb_b128: float = 0.05) -> list[dict[str, Any]]:
    """Track A Text (H10b): SEM-Hellinger vs Block-L2 & SEM-Softmax on scratch 384d BERT (fresh seeds 91, 92)."""
    d_out = 16 if smoke else 192
    h_dim = 64 if smoke else 768
    bsz = 8 if smoke else 128
    steps = 2 if smoke else 2000
    seeds = (91,) if smoke else (91, 92)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        common = {
            "seed": seed, "loss": "mmse_lw", "sigreg_lamb_b128": sigreg_lamb_b128,
            "batch": bsz, "d_out": d_out, "hidden_dim": h_dim, "steps": steps,
            "backbone_lr": 3e-4, "head_lr": 3e-4, "weight_decay": 5e-2, "warmup_steps": 200,
        }
        for arm_id, head_spec in [
            ("sem_hellinger_tau1", "sem_hellinger_tau1"),
            ("sem_hellinger_tau05", "sem_hellinger_tau05"),
            ("sem_hellinger_tau2", "sem_hellinger_tau2"),
            ("sem_softmax_tau1", "sem_softmax_tau1"),
            ("block_l2", "block_l2"),
            ("bn_mlp", "matched_bn_mlp"),
            ("none_mlp", "matched_none_mlp"),
            ("wide_linear", "matched_wide_linear"),
        ]:
            jobs.append({**common, "id": f"s{seed}-fr-scr384-{arm_id}", "head": head_spec})
    return jobs


def _job_fingerprint(suite: str, job: dict[str, Any], smoke: bool) -> dict[str, Any]:
    return {
        "schema": STAGE2_SCHEMA_VERSION,
        "suite": suite,
        "smoke": bool(smoke),
        "job": job,
        "fresh_gallery_sha256": gallery_sha256(),
    }


def _select_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.suite == "canary":
        jobs = stage2_canary_jobs(args.smoke)
    elif args.suite == "stage2_dim_batch":
        jobs = stage2_dim_batch_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "stage2_mlp_norm":
        jobs = stage2_mlp_norm_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "stage2_sigreg_diag":
        jobs = stage2_sigreg_diag_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "stage4_ood_bge":
        jobs = stage4_ood_bge_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "stage4_scratch_text384":
        jobs = stage4_scratch_text384_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "p1b_bge":
        jobs = p1b_bge_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "p1b_scr384":
        jobs = p1b_scr384_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    elif args.suite == "fisher_rao_scr384":
        jobs = fisher_rao_scr384_jobs(args.smoke, sigreg_lamb_b128=args.sigreg_lamb_b128)
    else:
        raise ValueError(f"Unknown suite: {args.suite!r}")

    if args.only_ids:
        requested = [x.strip() for x in args.only_ids.split(",") if x.strip()]
        valid = {j["id"] for j in jobs}
        unknown = sorted(set(requested) - valid)
        if unknown:
            raise ValueError(f"Unknown --only-ids for suite {args.suite}: {unknown}")
        keep = set(requested)
        jobs = [j for j in jobs if j["id"] in keep]
    return jobs


@torch.no_grad()
def _extract_compact_features(
    encoder: _CLSWrapper,
    head: nn.Module,
    tokenizer: Any,
    device: torch.device,
    texts_bundle: dict[str, list[str]],
    *,
    smoke: bool,
    meta: dict[str, Any],
    sweep_layers: tuple[int, int, int] = BERT_SWEEP_LAYERS,
) -> dict[str, Any]:
    """Extract compact FP16 features (~13 MB) on GPU immediately after training."""
    encoder.eval()
    head.eval()

    def _enc_single(split_key: str, texts: list[str]) -> Tensor:
        if smoke:
            # Distinct per-split, per-row deterministic token IDs with paired register correlation
            base_tag = split_key.rsplit("_", 1)[0]
            reg = int(split_key.rsplit("_", 1)[1]) if split_key[-1].isdigit() else 0
            seed_base = int(hashlib.sha256(base_tag.encode()).hexdigest()[:8], 16)
            ids_list = []
            for r_i in range(len(texts)):
                g = torch.Generator().manual_seed(seed_base + r_i)
                shared = torch.randint(4, 120, (8,), generator=g)
                g_reg = torch.Generator().manual_seed(seed_base + r_i + 100000 * (reg + 1))
                tail = torch.randint(4, 120, (4,), generator=g_reg)
                ids_list.append(torch.cat([shared, tail]))
            ids = torch.stack(ids_list).to(device)
            mask = torch.ones_like(ids)
            return encoder(ids, mask).float().cpu()
        out = _encode_texts(encoder, tokenizer, texts, device, batch_size=128)
        assert isinstance(out, Tensor)
        return out

    def _enc_layers(texts: list[str]) -> dict[int, Tensor]:
        l_early, l_mid, l_final = sweep_layers
        if smoke:
            x = _enc_single("val_0", texts)
            return {l_early: x * 0.9, l_mid: x * 0.95, l_final: x}
        out = _encode_texts(encoder, tokenizer, texts, device, batch_size=128, layers=sweep_layers)
        assert isinstance(out, dict)
        return out

    l_early, l_mid, l_final = sweep_layers
    ssl_0 = _enc_single("ssl_0", texts_bundle["ssl_0"])
    ssl_1 = _enc_single("ssl_1", texts_bundle["ssl_1"])
    fit_0 = _enc_single("fit_0", texts_bundle["fit_0"])
    fit_1 = _enc_single("fit_1", texts_bundle["fit_1"])
    val_0_layers = _enc_layers(texts_bundle["val_0"])
    val_0 = val_0_layers[l_final]
    val_1 = _enc_single("val_1", texts_bundle["val_1"])
    fresh_0 = _enc_single("fresh_0", texts_bundle["fresh_0"])
    fresh_1 = _enc_single("fresh_1", texts_bundle["fresh_1"])

    out_bundle: dict[str, Any] = {
        "_meta": {**meta, "sweep_layers": list(sweep_layers)},
        "ssl_0": ssl_0.half(),
        "ssl_1": ssl_1.half(),
        "fit_0": fit_0.half(),
        "fit_1": fit_1.half(),
        "fit_head_0": _apply_head(head, fit_0, device).half(),
        "fit_head_1": _apply_head(head, fit_1, device).half(),
        "val_0": val_0.half(),
        "val_1": val_1.half(),
        "val_l4_0": val_0_layers[l_early].half(),
        "val_l8_0": val_0_layers[l_mid].half(),
        "val_head_0": _apply_head(head, val_0, device).half(),
        "val_head_1": _apply_head(head, val_1, device).half(),
        "fresh_0": fresh_0.half(),
        "fresh_1": fresh_1.half(),
        "fresh_head_0": _apply_head(head, fresh_0, device).half(),
        "fresh_head_1": _apply_head(head, fresh_1, device).half(),
    }
    if hasattr(head, "project_base"):
        def _apply_hp(x_cpu: Tensor) -> Tensor:
            chunks = []
            for i in range(0, len(x_cpu), 256):
                chunks.append(head.project_base(x_cpu[i : i + 256].to(device)).float().cpu())
            return torch.cat(chunks, dim=0)

        out_bundle["fit_hp_0"] = _apply_hp(fit_0).half()
        out_bundle["fit_hp_1"] = _apply_hp(fit_1).half()
        out_bundle["val_hp_0"] = _apply_hp(val_0).half()
        out_bundle["val_hp_1"] = _apply_hp(val_1).half()
        out_bundle["fresh_hp_0"] = _apply_hp(fresh_0).half()
        out_bundle["fresh_hp_1"] = _apply_hp(fresh_1).half()
    if isinstance(head, SimplicialHellingerProjector):
        def _apply_logits(x_cpu: Tensor) -> Tensor:
            chunks = []
            for i in range(0, len(x_cpu), 256):
                chunks.append(head.forward_logits(x_cpu[i : i + 256].to(device)).float().cpu())
            return torch.cat(chunks, dim=0)

        val_log_0 = _apply_logits(val_0)
        val_log_1 = _apply_logits(val_1)
        out_bundle["_meta"]["simplicial_val_diag"] = compute_simplicial_diagnostics(
            val_log_0,
            num_blocks=head.num_blocks,
            tau=head.tau,
            mode=head.mode,
            views_logits=torch.stack([val_log_0, val_log_1], dim=0),
        )
        out_bundle["_meta"]["out_weight_frob"] = float(head.out_linear.weight.detach().float().norm().item())
    return out_bundle


def run_train(args: argparse.Namespace) -> None:
    """GPU training + compact FP16 feature extraction (zero CPU SVD overhead on GPU)."""
    from transformers import AutoTokenizer, BertConfig, BertModel

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data_root = Path(args.dataset_v2)
    out_dir = Path(args.output) / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_disk_guard(out_dir, min_free_gib=args.min_free_gib)

    rows, _ = load_dataset_no_test(data_root)
    ssl_rows = rows["ssl"][:64] if args.smoke else rows["ssl"]
    fit_rows = rows["fit"][:32] if args.smoke else rows["fit"]
    val_rows = rows["val"][:32] if args.smoke else rows["val"]

    fresh_full = fresh_stage2_gallery()
    verify_gallery_foils(fresh_full)
    fresh_gal = fresh_full[:32] if args.smoke else fresh_full

    rng_ssl = np.random.default_rng(74)
    ssl_eval_ids = rng_ssl.permutation(len(ssl_rows))[: (32 if args.smoke else 2048)].tolist()
    texts_bundle = {
        "ssl_0": [ssl_rows[i]["views"][0] for i in ssl_eval_ids],
        "ssl_1": [ssl_rows[i]["views"][1] for i in ssl_eval_ids],
        "fit_0": [r["views"][0] for r in fit_rows],
        "fit_1": [r["views"][1] for r in fit_rows],
        "val_0": [r["views"][0] for r in val_rows],
        "val_1": [r["views"][1] for r in val_rows],
        "fresh_0": [r["technical"] for r in fresh_gal],
        "fresh_1": [r["plain"] for r in fresh_gal],
    }

    is_scratch_384 = args.suite in ("stage4_scratch_text384", "p1b_scr384", "fisher_rao_scr384")
    is_bge = args.suite in ("stage4_ood_bge", "p1b_bge")
    model_id = "BAAI/bge-large-en-v1.5" if is_bge else MODEL_ID
    model_rev = "d4aa6901d3a41ba39fb536a557fa166f842b0e09" if is_bge else MODEL_REV
    sweep_layers = (8, 16, 24) if is_bge else BERT_SWEEP_LAYERS

    tokenizer = (
        None
        if args.smoke
        else AutoTokenizer.from_pretrained(model_id, local_files_only=True, revision=model_rev)
    )
    if args.smoke:
        tokens = [[list(range(2, 22)) for _ in range(6)] for _ in range(len(ssl_rows))]
        tok_ids = dict(cls_id=1, sep_id=2, mask_id=3, pad_id=0)
    else:
        tokens = [None] * len(ssl_rows)
        for start in range(0, len(ssl_rows), 512):
            block = ssl_rows[start : start + 512]
            flat = [v for r in block for v in r["views"]]
            enc = tokenizer(flat, add_special_tokens=False, truncation=True, max_length=126)["input_ids"]
            for j in range(len(block)):
                tokens[start + j] = enc[6 * j : 6 * j + 6]
        tok_ids = dict(
            cls_id=tokenizer.cls_token_id,
            sep_id=tokenizer.sep_token_id,
            mask_id=tokenizer.mask_token_id,
            pad_id=tokenizer.pad_token_id,
        )

    feat_dir = out_dir / "features"
    meta_dir = out_dir / "train_meta"
    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Extract `initial` and `random` BERT baselines once per suite for fresh_stage2_gallery controls
    for base_name in ("initial", "random"):
        base_pt = feat_dir / f"{base_name}.pt"
        base_fp = {"schema": STAGE2_SCHEMA_VERSION, "suite": args.suite, "smoke": bool(args.smoke), "baseline": base_name}
        if not base_pt.exists():
            torch.manual_seed(74)
            if args.smoke:
                cfg = BertConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, vocab_size=256)
                bert = BertModel(cfg, add_pooling_layer=False)
            elif is_scratch_384:
                cfg = BertConfig(
                    hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                    intermediate_size=1536, vocab_size=30522,
                )
                bert = BertModel(cfg, add_pooling_layer=False)
            else:
                bcfg = BertConfig.from_pretrained(model_id, local_files_only=True, revision=model_rev)
                bert = (
                    BertModel(bcfg, add_pooling_layer=False)
                    if base_name == "random"
                    else BertModel.from_pretrained(model_id, add_pooling_layer=False, local_files_only=True, revision=model_rev)
                )
            enc = _CLSWrapper(bert).to(device).eval()
            feats = _extract_compact_features(
                enc, nn.Identity().to(device), tokenizer, device, texts_bundle,
                smoke=args.smoke, meta=base_fp, sweep_layers=sweep_layers,
            )
            _atomic_save_pt(base_pt, feats)
            print(f"[train] Extracted baseline {base_name}", flush=True)

    jobs = _select_jobs(args)
    pool = np.arange(len(ssl_rows))

    for job in jobs:
        job_id = job["id"]
        fp = _job_fingerprint(args.suite, job, args.smoke)
        feat_file = feat_dir / f"{job_id}.pt"
        meta_file = meta_dir / f"{job_id}.json"
        if meta_file.exists():
            prior_m = json.loads(meta_file.read_text())
            if prior_m.get("_fp") == fp and (prior_m.get("status") == "diverged" or feat_file.exists()):
                print(f"[train] skip verified completed {job_id} ({prior_m.get('status')})", flush=True)
                continue
            raise RuntimeError(f"Mismatched prior metadata for {job_id} in {meta_file}")

        _check_disk_guard(out_dir, min_free_gib=args.min_free_gib)
        seed = int(job["seed"])
        batch_size = int(job["batch"])
        d_out = int(job["d_out"])
        total_steps = int(job["steps"])
        resume_path = out_dir / f"resume_{job_id}.pt"

        # Build encoder first, then head with CPU-only generator, then reset torch RNG cleanly
        torch.manual_seed(seed)
        if args.smoke:
            cfg = BertConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, vocab_size=256)
            bert = BertModel(cfg, add_pooling_layer=False)
            d_in = 32
        elif is_scratch_384:
            cfg = BertConfig(
                hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                intermediate_size=1536, vocab_size=30522,
            )
            bert = BertModel(cfg, add_pooling_layer=False)
            d_in = 384
        else:
            bert = BertModel.from_pretrained(model_id, add_pooling_layer=False, local_files_only=True, revision=model_rev)
            d_in = int(bert.config.hidden_size)
        bert.set_attn_implementation("eager")
        encoder = _CLSWrapper(bert).to(device)
        ln_weight = bert.encoder.layer[-1].output.LayerNorm.weight.detach().cpu().to(torch.float64)
        ln_null_dir = 1.0 / torch.where(ln_weight.abs() > 1e-8, ln_weight, torch.ones_like(ln_weight))
        ctor_spec_dict: dict[str, Any] | None = None
        if job["head"] == "ctor":
            ctor_spec = design_projector(**job["ctor_kwargs"])
            ctor_spec_dict = {
                "head_class": ctor_spec.head_class,
                "d_out": ctor_spec.d_out,
                "hidden_dim": ctor_spec.hidden_dim,
                "n_hidden": ctor_spec.n_hidden,
                "norm": ctor_spec.norm,
                "activation": ctor_spec.activation,
                "deploy_layer": ctor_spec.deploy_layer,
                "evidence_tier": ctor_spec.evidence_tier,
            }
            head = build_projector(ctor_spec, seed=seed + 17000).to(device)
        else:
            head = build_stage2_head(
                job["head"],
                d_in,
                d_out,
                seed=seed,
                ln_null_dir=ln_null_dir,
                hidden_dim_override=job.get("hidden_dim"),
            ).to(device)
        criterion, loss_meta = build_stage2_criterion(
            job["loss"], batch_size, sigreg_lamb_b128=float(job["sigreg_lamb_b128"])
        )
        criterion = criterion.to(device)

        # Guarantee identical CPU + CUDA dropout/slice RNG start across all head specs
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        wd_val = float(job.get("weight_decay", TRAIN_DEFAULTS["weight_decay"]))
        head_decay, head_no_decay = [], []
        for hname, hp_param in head.named_parameters():
            if not hp_param.requires_grad:
                continue
            # Keep orthogonal parametrization generators free of weight decay so they are not
            # pulled back toward their initial Haar base matrix.
            if "parametrizations." in hname:
                head_no_decay.append(hp_param)
            else:
                head_decay.append(hp_param)
        head_params = head_decay + head_no_decay
        param_groups: list[dict[str, Any]] = [{"params": list(encoder.parameters()), "weight_decay": wd_val}]
        lrs = [float(job.get("backbone_lr", TRAIN_DEFAULTS["backbone_lr"]))]
        if head_decay:
            param_groups.append({"params": head_decay, "weight_decay": wd_val})
            lrs.append(float(job.get("head_lr", TRAIN_DEFAULTS["head_lr"])))
        if head_no_decay:
            param_groups.append({"params": head_no_decay, "weight_decay": 0.0})
            lrs.append(float(job.get("head_lr", TRAIN_DEFAULTS["head_lr"])))
        optimizer = torch.optim.AdamW(param_groups)

        start_step = 0
        elapsed_prior = 0.0
        loss_history: list[dict[str, float]] = []
        n_clipped = 0
        proj_norms: list[float] = []
        bb_norms: list[float] = []
        diverged_reason: str | None = None

        if resume_path.exists():
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            if ckpt.get("_fp") != fp:
                raise RuntimeError(f"Stale resume checkpoint {resume_path}")
            encoder.load_state_dict(ckpt["encoder"])
            head.load_state_dict(ckpt["head"])
            criterion.load_state_dict(ckpt["criterion"])
            optimizer.load_state_dict(ckpt["optimizer"])
            torch.set_rng_state(ckpt["cpu_rng"])
            if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(ckpt["cuda_rng"])
            start_step = int(ckpt["step"])
            elapsed_prior = float(ckpt["elapsed_seconds"])
            loss_history = ckpt["loss_history"]
            n_clipped = int(ckpt["n_clipped"])
            proj_norms = ckpt["proj_norms"]
            bb_norms = ckpt["bb_norms"]
            print(f"[train] resumed {job_id} at step {start_step}", flush=True)

        warm = 1 if args.smoke else int(job.get("warmup_steps", TRAIN_DEFAULTS["warmup_steps"]))
        chunk_size = 8 if args.smoke else (64 if is_bge else 128)
        sched_den = max(total_steps - warm, 1)
        t0 = time.monotonic()

        for it in range(start_step, total_steps):
            encoder.train()
            head.train()
            epoch, offset = divmod(it * batch_size, len(pool))
            perm_e = np.random.default_rng([seed, epoch, 0]).permutation(pool)
            batch_ids = perm_e[offset : offset + batch_size]
            if len(batch_ids) < batch_size:
                perm_next = np.random.default_rng([seed, epoch + 1, 0]).permutation(pool)
                batch_ids = np.r_[batch_ids, perm_next[: batch_size - len(batch_ids)]]

            ids, mask = _sample_cropped_token_views(
                tokens, batch_ids,
                n_views=TRAIN_DEFAULTS["n_views"], n_global=TRAIN_DEFAULTS["n_global"],
                gscale=TRAIN_DEFAULTS["gscale"], lscale=TRAIN_DEFAULTS["lscale"],
                mask_ratio=TRAIN_DEFAULTS["mask_ratio"], max_length=TRAIN_DEFAULTS["max_length"],
                rng=np.random.default_rng([seed, it, 33]), **tok_ids,
            )

            lr_scale = min(
                (it + 1) / warm,
                0.5 * (1.0 + math.cos(math.pi * max(0, it - warm) / sched_den)),
            )
            for pg, base_lr in zip(optimizer.param_groups, lrs, strict=True):
                pg["lr"] = base_lr * lr_scale

            optimizer.zero_grad(set_to_none=True)
            chunks_in = [
                (x.to(device), m.to(device))
                for x, m in zip(ids.split(chunk_size), mask.split(chunk_size), strict=True)
            ]
            states, parts = [], []
            for pair in chunks_in:
                states.append((
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state() if device.type == "cuda" else None,
                ))
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    parts.append(encoder(*pair).float())
            h = torch.cat(parts).detach().requires_grad_()
            if hasattr(head, "forward_logits") and hasattr(head, "map_logits"):
                logits_step = head.forward_logits(h)
                if logits_step.requires_grad:
                    logits_step.retain_grad()
                y = head.map_logits(logits_step)
            else:
                logits_step = None
                y = head(h)
            loss, loss_metrics = criterion(
                y.reshape(TRAIN_DEFAULTS["n_views"], batch_size, -1), return_metrics=True
            )
            if not bool(torch.isfinite(loss).item()):
                diverged_reason = f"non-finite loss at step {it + 1}"
                break

            loss.backward()
            logit_grad_norm_step = (
                float(logits_step.grad.detach().float().norm().item())
                if logits_step is not None and logits_step.grad is not None
                else None
            )
            after_state = (
                torch.get_rng_state(),
                torch.cuda.get_rng_state() if device.type == "cuda" else None,
            )
            for pair, (cpu_s, gpu_s), dh in zip(
                chunks_in, states, h.grad.split(chunk_size), strict=True
            ):
                torch.set_rng_state(cpu_s)
                if gpu_s is not None:
                    torch.cuda.set_rng_state(gpu_s)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    replay = encoder(*pair).float()
                replay.backward(dh)
            torch.set_rng_state(after_state[0])
            if after_state[1] is not None:
                torch.cuda.set_rng_state(after_state[1])

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + head_params, max_norm=1.0
                ).item()
            )
            if not math.isfinite(grad_norm):
                diverged_reason = f"non-finite grad_norm at step {it + 1}"
                break
            if grad_norm > 1.0:
                n_clipped += 1
            optimizer.step()

            step_num = it + 1
            if step_num in (1, 100, 250, 500, 750, 1000, 1500, 2000) or step_num == total_steps:
                bb_n = float(h.detach().norm(dim=-1).mean().item())
                pr_n = float(y.detach().norm(dim=-1).mean().item())
                pr_rms = float(y.detach().pow(2).mean().sqrt().item())
                bb_norms.append(bb_n)
                proj_norms.append(pr_n)
                rec = {
                    "step": step_num,
                    "loss": float(loss.detach().item()),
                    "grad_norm": grad_norm,
                    "backbone_norm_mean": round(bb_n, 4),
                    "proj_norm_mean": round(pr_n, 4),
                    "proj_rms": round(pr_rms, 4),
                }
                if logit_grad_norm_step is not None:
                    rec["logit_grad_norm"] = logit_grad_norm_step
                for mk, mv in loss_metrics.items():
                    rec[mk] = float(mv.item()) if hasattr(mv, "item") else float(mv)
                if isinstance(head, SimplicialHellingerProjector) and logits_step is not None:
                    lg = logits_step.detach().reshape(TRAIN_DEFAULTS["n_views"], batch_size, -1)
                    rec["simplicial"] = compute_simplicial_diagnostics(
                        lg[0],
                        num_blocks=head.num_blocks,
                        tau=head.tau,
                        mode=head.mode,
                        views_logits=lg,
                    )
                    rec["out_weight_frob"] = float(head.out_linear.weight.detach().float().norm().item())
                loss_history.append(rec)
                if args.suite == "fisher_rao_scr384" and (step_num in (100, 250, 500, 1000, 1500, 2000) or step_num == total_steps):
                    import os

                    from safetensors.torch import save_file

                    snap_dir = out_dir / "checkpoints" / job_id / f"step{step_num:04d}"
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    enc_state = {f"encoder.{k}": v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()}
                    head_state = {f"head.{k}": v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
                    w_path = snap_dir / "model.safetensors"
                    w_tmp = snap_dir / "model.safetensors.tmp"
                    save_file({**enc_state, **head_state}, str(w_tmp))
                    os.replace(w_tmp, w_path)
                    csha = hashlib.sha256(w_path.read_bytes()).hexdigest()
                    _atomic_write_json(snap_dir / "config.json", {"job": job, "step": step_num, "checkpoint_sha256": csha})

            # Optional forced interruption for unit-test resume parity
            if args.interrupt_after_step and step_num == args.interrupt_after_step:
                _check_disk_guard(out_dir, min_free_gib=args.min_free_gib)
                tmp_r = resume_path.with_suffix(".tmp")
                torch.save({
                    "_fp": fp, "step": step_num, "elapsed_seconds": elapsed_prior + (time.monotonic() - t0),
                    "encoder": encoder.state_dict(), "head": head.state_dict(),
                    "criterion": criterion.state_dict(), "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    "loss_history": loss_history, "n_clipped": n_clipped,
                    "proj_norms": proj_norms, "bb_norms": bb_norms,
                }, tmp_r)
                tmp_r.replace(resume_path)
                print(f"[train] Interrupted {job_id} at step {step_num} as requested", flush=True)
                return

            if (not args.smoke) and step_num % 250 == 0 and step_num < total_steps:
                _check_disk_guard(out_dir, min_free_gib=args.min_free_gib)
                tmp_r = resume_path.with_suffix(".tmp")
                torch.save({
                    "_fp": fp, "step": step_num, "elapsed_seconds": elapsed_prior + (time.monotonic() - t0),
                    "encoder": encoder.state_dict(), "head": head.state_dict(),
                    "criterion": criterion.state_dict(), "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                    "loss_history": loss_history, "n_clipped": n_clipped,
                    "proj_norms": proj_norms, "bb_norms": bb_norms,
                }, tmp_r)
                tmp_r.replace(resume_path)

        total_wall = elapsed_prior + (time.monotonic() - t0)
        if diverged_reason is None:
            feats = _extract_compact_features(
                encoder, head, tokenizer, device, texts_bundle,
                smoke=args.smoke, meta={**fp, "ctor_spec": ctor_spec_dict}, sweep_layers=sweep_layers,
            )
            _atomic_save_pt(feat_file, feats)

        summary = {
            "_fp": fp,
            "status": "diverged" if diverged_reason else "ok",
            "diverged_reason": diverged_reason,
            "job": job,
            "loss_meta": loss_meta,
            "wall_seconds": round(total_wall, 2),
            "clip_rate": round(n_clipped / max(total_steps, 1), 4),
            "final_loss": loss_history[-1]["loss"] if loss_history else None,
            "final_proj_rms": loss_history[-1]["proj_rms"] if loss_history else None,
            "loss_history": loss_history,
        }
        _atomic_write_json(meta_file, summary)
        if resume_path.exists():
            resume_path.unlink()
        print(
            f"[train] {job_id}: status={summary['status']} wall={total_wall:.1f}s "
            f"clip={summary['clip_rate']:.3f} loss={summary['final_loss']}",
            flush=True,
        )


def run_eval(args: argparse.Namespace) -> None:
    """100% CPU full statistical evaluation of all completed runs in a Stage 2 suite."""
    data_root = Path(args.dataset_v2)
    out_dir = Path(args.output) / args.suite
    feat_dir = out_dir / "features"
    meta_dir = out_dir / "train_meta"

    rows, arrays = load_dataset_no_test(data_root)
    ssl_rows = rows["ssl"][:64] if args.smoke else rows["ssl"]
    fit_rows = rows["fit"][:32] if args.smoke else rows["fit"]
    val_rows = rows["val"][:32] if args.smoke else rows["val"]
    fit_n, val_n = len(fit_rows), len(val_rows)
    fit_groups = [r["facts"] for r in fit_rows]
    val_scopes = (
        ["familiar" if i % 2 == 0 else "novel" for i in range(val_n)]
        if args.smoke
        else [r["scope"] for r in val_rows]
    )
    val_blocks = np.asarray(
        [i // 4 for i in range(val_n)] if args.smoke else [r["block"] for r in val_rows],
        dtype=np.int64,
    )
    val_strata = np.zeros(val_n, dtype=np.int64)
    sc_arr = np.asarray(val_scopes)

    fresh_full = fresh_stage2_gallery()
    fresh_sha = verify_gallery_foils(fresh_full)
    fresh_gal = fresh_full[:32] if args.smoke else fresh_full
    fresh_foils = [
        [f if f < len(fresh_gal) else (i ^ 1) % len(fresh_gal) for f in r["foils"]]
        for i, r in enumerate(fresh_gal)
    ]
    fresh_blocks = np.asarray([r["block"] for r in fresh_gal], dtype=np.int64)
    fresh_strata = np.zeros(len(fresh_gal), dtype=np.int64)

    # TF-IDF lexical control on fresh_stage2_gallery & Dataset v2 val
    tfidf = TfidfVectorizer(max_features=4096).fit(t for r in ssl_rows for t in r["views"])
    tf_a = tfidf.transform([r["technical"] for r in fresh_gal]).toarray()
    tf_b = tfidf.transform([r["plain"] for r in fresh_gal]).toarray()
    tf_sim = _l2_normalize(tf_a) @ _l2_normalize(tf_b).T
    tfidf_fresh = _strip_private(
        score_hard_gallery_directional(tf_sim, tf_sim.T, fresh_foils, fresh_blocks.tolist())
    )

    inner_ts_std = args.suite in (
        "stage4_ood_bge",
        "stage4_scratch_text384",
        "p1b_bge",
        "p1b_scr384",
        "fisher_rao_scr384",
    )
    c22_fit, c22_meta = compute_catch22_fft_features(arrays["fit_signal"][:fit_n], require_pycatch22=not args.smoke)
    c22_val, _ = compute_catch22_fft_features(arrays["val_signal"][:val_n], require_pycatch22=not args.smoke)
    rnd_fit = compute_random_init_ts_features(arrays["fit_signal"][:fit_n])
    rnd_val = compute_random_init_ts_features(arrays["val_signal"][:val_n])
    raw_anchors = {
        "mantis": (arrays["fit_mantis"][:fit_n], arrays["val_mantis"][:val_n]),
        "fft": (arrays["fit_fft"][:fit_n], arrays["val_fft"][:val_n]),
        "catch22_fft": (c22_fit, c22_val),
        "random_init_ts": (rnd_fit, rnd_val),
    }
    std_anchors = {k: standardize_fit_val(a, b) for k, (a, b) in raw_anchors.items()}
    anchors = raw_anchors if inner_ts_std else std_anchors
    perm_idx = np.random.default_rng(12345).permutation(val_n)

    eval_names: list[str] = []
    for base_name in ("initial", "random"):
        if (feat_dir / f"{base_name}.pt").exists():
            eval_names.append(base_name)
    for mf in sorted(meta_dir.glob("*.json")):
        eval_names.append(mf.stem)

    per_run: dict[str, Any] = {}
    row_store: dict[str, dict[str, np.ndarray]] = {}

    for name in eval_names:
        meta_file = meta_dir / f"{name}.json"
        train_meta = json.loads(meta_file.read_text()) if meta_file.exists() else {"status": "baseline"}
        if train_meta.get("status") == "diverged":
            per_run[name] = {"train_meta": train_meta, "status": "diverged"}
            continue
        pt_path = feat_dir / f"{name}.pt"
        if not pt_path.exists():
            continue
        pt = torch.load(pt_path, map_location="cpu", weights_only=True)

        ssl_all = np.concatenate([pt["ssl_0"].float().numpy(), pt["ssl_1"].float().numpy()], axis=0)
        fit_0, fit_1 = pt["fit_0"].float().numpy(), pt["fit_1"].float().numpy()
        fit_h0, fit_h1 = pt["fit_head_0"].float().numpy(), pt["fit_head_1"].float().numpy()
        val_0, val_1 = pt["val_0"].float().numpy(), pt["val_1"].float().numpy()
        val_l4, val_l8 = pt["val_l4_0"].float().numpy(), pt["val_l8_0"].float().numpy()
        val_h0, val_h1 = pt["val_head_0"].float().numpy(), pt["val_head_1"].float().numpy()
        fr_0, fr_1 = pt["fresh_0"].float().numpy(), pt["fresh_1"].float().numpy()
        fr_h0, fr_h1 = pt["fresh_head_0"].float().numpy(), pt["fresh_head_1"].float().numpy()

        mu_ssl = fit_center_only(ssl_all)
        zca_mu, zca_w, zca_shrink = fit_zca_ledoit_wolf(ssl_all)
        ridge_t2p = fit_centered_cv_ridge(fit_0, fit_1, fit_groups, select_k=1)
        ridge_p2t = fit_centered_cv_ridge(fit_1, fit_0, fit_groups, select_k=1)

        def _cos_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            s = _l2_normalize(a) @ _l2_normalize(b).T
            return s, s.T

        def _ridge_sims(
            a: np.ndarray, b: np.ndarray,
            rt: dict[str, Any] = ridge_t2p, rp: dict[str, Any] = ridge_p2t,
        ) -> tuple[np.ndarray, np.ndarray]:
            pa, _ = apply_centered_ridge(a, rt)
            pb, _ = apply_centered_ridge(b, rp)
            tb = _l2_normalize(b) - rt["mu_y"]
            ta = _l2_normalize(a) - rp["mu_y"]
            return _l2_normalize(pa) @ _l2_normalize(tb).T, _l2_normalize(pb) @ _l2_normalize(ta).T

        modes_sims = {
            "raw_cosine": (_cos_pair(fr_0, fr_1), _cos_pair(val_0, val_1)),
            "head_kept_raw_cosine": (_cos_pair(fr_h0, fr_h1), _cos_pair(val_h0, val_h1)),
            "center_only_ssl": (
                _cos_pair(apply_center_only(fr_0, mu_ssl), apply_center_only(fr_1, mu_ssl)),
                _cos_pair(apply_center_only(val_0, mu_ssl), apply_center_only(val_1, mu_ssl)),
            ),
            "zca_lw_ssl": (
                _cos_pair(apply_zca(fr_0, zca_mu, zca_w), apply_zca(fr_1, zca_mu, zca_w)),
                _cos_pair(apply_zca(val_0, zca_mu, zca_w), apply_zca(val_1, zca_mu, zca_w)),
            ),
            "linear_ridge_text": (_ridge_sims(fr_0, fr_1), _ridge_sims(val_0, val_1)),
        }
        if "val_hp_0" in pt and "val_hp_1" in pt and "fresh_hp_0" in pt and "fresh_hp_1" in pt:
            modes_sims["hp_raw_cosine"] = (
                _cos_pair(pt["fresh_hp_0"].float().numpy(), pt["fresh_hp_1"].float().numpy()),
                _cos_pair(pt["val_hp_0"].float().numpy(), pt["val_hp_1"].float().numpy()),
            )

        text_eval: dict[str, Any] = {
            "zca_lw_shrinkage": zca_shrink,
            "ridge_t2p_alpha": ridge_t2p["alpha"],
            "ridge_t2p_lower_bound": ridge_t2p["at_lower_bound"],
            "modes": {},
        }
        row_store[name] = {}

        for mname, ((sf_fwd, sf_rev), (sv_fwd, sv_rev)) in modes_sims.items():
            s_fresh = score_hard_gallery_directional(sf_fwd, sf_rev, fresh_foils, fresh_blocks.tolist())
            s_vfoil = score_val_one_factor_foils(sv_fwd, sv_rev, val_rows)

            def _dir_r(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                d_v = np.diag(s)[:, None]
                hi = (s > d_v).sum(axis=1)
                ti = (s == d_v).sum(axis=1)
                return np.clip((1.0 - hi) / ti, 0.0, 1.0), np.clip((10.0 - hi) / ti, 0.0, 1.0)

            c1_f, c10_f = _dir_r(sv_fwd)
            c1_r, c10_r = _dir_r(sv_rev)
            c1_sym = 0.5 * (c1_f + c1_r)
            c10_sym = 0.5 * (c10_f + c10_r)

            row_store[name][f"{mname}__val_r1_sym"] = c1_sym
            row_store[name][f"{mname}__fresh_foil"] = s_fresh["_per_row_foil"]
            text_eval["modes"][mname] = {
                "fresh_gallery": _strip_private(s_fresh),
                "val_r1_all": float(c1_sym.mean()),
                "val_r1_fwd": float(c1_f.mean()),
                "val_r1_rev": float(c1_r.mean()),
                "val_r1_familiar": float(c1_sym[sc_arr == "familiar"].mean()),
                "val_r1_novel": float(c1_sym[sc_arr == "novel"].mean()),
                "val_r10_all": float(c10_sym.mean()),
                "val_r10_novel": float(c10_sym[sc_arr == "novel"].mean()),
                "val_1f": s_vfoil,
            }

        # Full PRH cross-modal evaluation (BOTH directions + head-kept + layer sweep + perm-null)
        sweep_layers = tuple(pt.get("_meta", {}).get("sweep_layers", (4, 8, 12)))
        kh, kz = centered_trace_gram(val_0), centered_trace_gram(val_h0)
        prh: dict[str, Any] = {
            "encoder_geometry_val": compute_rankme_and_pr(val_0),
            "head_geometry_val": compute_rankme_and_pr(val_h0),
            "head_gram_distortion_frob": float(np.linalg.norm(kh - kz, "fro")),
            "head_vs_encoder_ucka": unbiased_cka(val_0, val_h0),
            "layer_sweep_mantis_intrinsic": {
                f"L{li}": {
                    "ucka": unbiased_cka(arr, std_anchors["mantis"][1]),
                    "mnn10": mutual_knn(arr, std_anchors["mantis"][1], k=10),
                }
                for li, arr in zip(sweep_layers, (val_l4, val_l8, val_0), strict=True)
            },
            "anchors": {},
        }
        has_hp = "val_hp_0" in pt and "fit_hp_0" in pt
        if has_hp:
            fit_hp0 = pt["fit_hp_0"].float().numpy()
            val_hp0 = pt["val_hp_0"].float().numpy()
            xc_hp = val_hp0.astype(np.float64) - val_hp0.astype(np.float64).mean(axis=0, keepdims=True)
            zc_hp = val_h0.astype(np.float64) - val_h0.astype(np.float64).mean(axis=0, keepdims=True)
            fc_hp = zc_hp - xc_hp
            energy_hp = max(float(np.sum(xc_hp * xc_hp)), 1e-12)
            realized_rho = float(np.linalg.norm(fc_hp, "fro") / math.sqrt(energy_hp))
            khp_raw = xc_hp @ xc_hp.T
            kz_raw = zc_hp @ zc_hp.T
            r_ret_energy = float(np.linalg.norm(kz_raw - khp_raw, "fro") / energy_hp)
            hc_full = val_0.astype(np.float64) - val_0.astype(np.float64).mean(axis=0, keepdims=True)
            kh_raw = hc_full @ hc_full.T
            r_disc_over_kh = float(
                np.linalg.norm(kh_raw - khp_raw, "fro") / max(float(np.linalg.norm(kh_raw, "fro")), 1e-12)
            )
            # Per-direction residual ratio along SVD basis of xc_hp
            _, s_x, vt_x = np.linalg.svd(xc_hp, full_matrices=False)
            f_proj_norms = np.linalg.norm(fc_hp @ vt_x.T, axis=0)
            dir_ratios = f_proj_norms / np.maximum(s_x, 1e-8)
            prh["hp_diagnostics"] = {
                "hp_geometry_val": compute_rankme_and_pr(val_hp0),
                "realized_rho_val": realized_rho,
                "energy_bound_2rho_rho2": float(2.0 * realized_rho + realized_rho**2),
                "r_retained_energy_norm": r_ret_energy,
                "r_retained_over_khp": float(
                    np.linalg.norm(kz_raw - khp_raw, "fro")
                    / max(float(np.linalg.norm(khp_raw, "fro")), 1e-12)
                ),
                "r_discarded_over_kh": r_disc_over_kh,
                "hp_vs_z_ucka": float(unbiased_cka(val_hp0, val_h0)),
                "dir_residual_ratio_median": float(np.median(dir_ratios)),
                "dir_residual_ratio_p90": float(np.percentile(dir_ratios, 90)),
            }
        fit_h_zca = apply_zca(fit_0, zca_mu, zca_w)
        val_h_zca = apply_zca(val_0, zca_mu, zca_w)
        # Damped Tikhonov-ZCA(H) with eta=0.7 (H7c universal sweet spot)
        tikh_mu = ssl_all.astype(np.float64).mean(axis=0, keepdims=True)
        xc_ssl = ssl_all.astype(np.float64) - tikh_mu
        cov_ssl = (xc_ssl.T @ xc_ssl) / max(len(xc_ssl) - 1, 1)
        eig_vals, eig_vecs = np.linalg.eigh(0.5 * (cov_ssl + cov_ssl.T))
        tr_avg = max(float(np.mean(np.maximum(eig_vals, 0.0))), 1e-12)
        lam_tikh = 0.7 * tr_avg
        tikh_w = (eig_vecs * (1.0 / np.sqrt(np.maximum(eig_vals, 0.0) + lam_tikh))[None, :]) @ eig_vecs.T
        fit_h_tikh = ((fit_0.astype(np.float64) - tikh_mu) @ tikh_w).astype(np.float32)
        val_h_tikh = ((val_0.astype(np.float64) - tikh_mu) @ tikh_w).astype(np.float32)
        t2ts_std = "y" if inner_ts_std else "none"
        ts2t_std = "x" if inner_ts_std else "none"
        for aname, (y_fit, y_val) in anchors.items():
            _, y_val_std = std_anchors[aname]
            t2ts_h = _evaluate_cross_modal_pair(
                fit_0, val_0, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
            )
            p2ts_h = _evaluate_cross_modal_pair(
                fit_1, val_1, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
            )
            ts2t_h = _evaluate_cross_modal_pair(
                y_fit, y_val, fit_0, val_0, fit_groups, val_scopes, standardize_side=ts2t_std
            )
            ts2p_h = _evaluate_cross_modal_pair(
                y_fit, y_val, fit_1, val_1, fit_groups, val_scopes, standardize_side=ts2t_std
            )
            t2ts_z = _evaluate_cross_modal_pair(
                fit_h0, val_h0, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
            )
            p2ts_z = _evaluate_cross_modal_pair(
                fit_h1, val_h1, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
            )
            ts2t_z = _evaluate_cross_modal_pair(
                y_fit, y_val, fit_h0, val_h0, fit_groups, val_scopes, standardize_side=ts2t_std
            )
            t2ts_hzca = _evaluate_cross_modal_pair(
                fit_h_zca, val_h_zca, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
            )
            t2ts_htikh = _evaluate_cross_modal_pair(
                fit_h_tikh, val_h_tikh, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
            )
            # Matched common-rank TS subspace (r = head_dim) on fit-standardized anchor (no PC-whitening)
            y_fit_s, y_val_s = std_anchors[aname]
            r_match = min(int(fit_h0.shape[1]), int(fit_0.shape[1]), int(y_fit_s.shape[1]))
            y_mu_s = y_fit_s.astype(np.float64).mean(axis=0, keepdims=True)
            _, _, vt_y = np.linalg.svd(y_fit_s.astype(np.float64) - y_mu_s, full_matrices=False)
            proj_y = vt_y[:r_match].T
            y_fit_r = ((y_fit_s.astype(np.float64) - y_mu_s) @ proj_y).astype(np.float32)
            y_val_r = ((y_val_s.astype(np.float64) - y_mu_s) @ proj_y).astype(np.float32)
            t2ts_h_matched_r = _evaluate_cross_modal_pair(
                fit_0, val_0, y_fit_r, y_val_r, fit_groups, val_scopes, standardize_side="none"
            )
            t2ts_z_matched_r = _evaluate_cross_modal_pair(
                fit_h0, val_h0, y_fit_r, y_val_r, fit_groups, val_scopes, standardize_side="none"
            )
            t2ts_hp = (
                _evaluate_cross_modal_pair(
                    fit_hp0, val_hp0, y_fit, y_val, fit_groups, val_scopes, standardize_side=t2ts_std
                )
                if has_hp
                else None
            )
            ts2t_hp = (
                _evaluate_cross_modal_pair(
                    y_fit, y_val, fit_hp0, val_hp0, fit_groups, val_scopes, standardize_side=ts2t_std
                )
                if has_hp
                else None
            )

            if aname == "mantis":
                row_store[name]["mantis_tech_ridge"] = t2ts_h["ridge"]["_csls_credit10"]
                row_store[name]["mantis_plain_ridge"] = p2ts_h["ridge"]["_csls_credit10"]
                row_store[name]["mantis_ts2tech_ridge"] = ts2t_h["ridge"]["_csls_credit10"]
                row_store[name]["mantis_tech_proc"] = t2ts_h["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_ts2tech_proc"] = ts2t_h["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_hzca_tech_proc"] = t2ts_hzca["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_htikh_tech_proc"] = t2ts_htikh["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_h_matched_r_proc"] = t2ts_h_matched_r["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_z_matched_r_proc"] = t2ts_z_matched_r["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_head_tech_ridge"] = t2ts_z["ridge"]["_csls_credit10"]
                row_store[name]["mantis_head_tech_proc"] = t2ts_z["procrustes"]["_csls_credit10"]
                row_store[name]["mantis_head_ts2tech_ridge"] = ts2t_z["ridge"]["_csls_credit10"]
                row_store[name]["mantis_head_ts2tech_proc"] = ts2t_z["procrustes"]["_csls_credit10"]
                if t2ts_hp is not None and ts2t_hp is not None:
                    row_store[name]["mantis_hp_tech_ridge"] = t2ts_hp["ridge"]["_csls_credit10"]
                    row_store[name]["mantis_hp_tech_proc"] = t2ts_hp["procrustes"]["_csls_credit10"]
                    row_store[name]["mantis_hp_ts2tech_proc"] = ts2t_hp["procrustes"]["_csls_credit10"]

            prh["anchors"][aname] = {
                "intrinsic_encoder_ucka": unbiased_cka(val_0, y_val_std),
                "intrinsic_encoder_mnn10": mutual_knn(val_0, y_val_std, k=10),
                "intrinsic_head_ucka": unbiased_cka(val_h0, y_val_std),
                "intrinsic_head_mnn10": mutual_knn(val_h0, y_val_std, k=10),
                "intrinsic_perm_null_ucka": unbiased_cka(val_0, y_val_std[perm_idx]),
                "intrinsic_perm_null_mnn10": mutual_knn(val_0, y_val_std[perm_idx], k=10),
                "encoder_tech_to_ts": _strip_private(t2ts_h),
                "encoder_plain_to_ts": _strip_private(p2ts_h),
                "encoder_ts_to_tech": _strip_private(ts2t_h),
                "encoder_ts_to_plain": _strip_private(ts2p_h),
                "encoder_zca_tech_to_ts": _strip_private(t2ts_hzca),
                "encoder_tikhonov_zca_eta07_tech_to_ts": _strip_private(t2ts_htikh),
                "encoder_matched_rank_tech_to_ts": _strip_private(t2ts_h_matched_r),
                "head_matched_rank_tech_to_ts": _strip_private(t2ts_z_matched_r),
                "matched_rank_r": int(r_match),
                "head_tech_to_ts": _strip_private(t2ts_z),
                "head_plain_to_ts": _strip_private(p2ts_z),
                "head_ts_to_tech": _strip_private(ts2t_z),
                **({"hp_tech_to_ts": _strip_private(t2ts_hp), "hp_ts_to_tech": _strip_private(ts2t_hp)} if t2ts_hp is not None and ts2t_hp is not None else {}),
            }

        per_run[name] = {"status": "ok", "train_meta": train_meta, "text": text_eval, "prh": prh}
        print(
            f"[eval] {name}: valNovR1={text_eval['modes']['raw_cosine']['val_r1_novel']*100:.2f}% "
            f"freshFoil={text_eval['modes']['raw_cosine']['fresh_gallery']['foil_acc_overall']*100:.2f}% "
            f"ridgeNov={text_eval['modes']['linear_ridge_text']['val_r1_novel']*100:.2f}% | "
            f"M_T={prh['anchors']['mantis']['encoder_tech_to_ts']['ridge']['csls_r10']*100:.2f}% "
            f"M_TS2T={prh['anchors']['mantis']['encoder_ts_to_tech']['ridge']['csls_r10']*100:.2f}% "
            f"EncRM={prh['encoder_geometry_val']['rankme']:.1f}",
            flush=True,
        )

    # Save row-level credits in compact npz so any custom paired contrast CI can be recomputed later!
    np.savez_compressed(
        out_dir / "row_credits.npz",
        val_blocks=val_blocks,
        val_novel_mask=(sc_arr == "novel"),
        fresh_blocks=fresh_blocks,
        **{f"{rname}__{k}": v for rname, rd in row_store.items() for k, v in rd.items()},
    )
    report = {
        "schema_version": STAGE2_SCHEMA_VERSION,
        "suite": args.suite,
        "smoke": bool(args.smoke),
        "inner_fold_ts_standardize": bool(inner_ts_std),
        "fresh_gallery_sha256": fresh_sha,
        "catch22_meta": c22_meta,
        "tfidf_fresh": tfidf_fresh,
        "runs": per_run,
    }
    # Add example stratified CI sanity summary if both `initial` and at least one trained run exist
    trained_ok = [n for n in per_run if n not in ("initial", "random") and per_run[n].get("status") == "ok"]
    if "initial" in row_store and trained_ok:
        first = trained_ok[0]
        report["sanity_ci_first_vs_initial_fresh_foil"] = stratified_block_bootstrap(
            row_store[first]["raw_cosine__fresh_foil"] - row_store["initial"]["raw_cosine__fresh_foil"],
            fresh_blocks, fresh_strata,
        )
        report["sanity_ci_first_vs_initial_val_r1"] = stratified_block_bootstrap(
            row_store[first]["raw_cosine__val_r1_sym"] - row_store["initial"]["raw_cosine__val_r1_sym"],
            val_blocks, val_strata,
        )

    _atomic_write_json(out_dir / "stage2_eval.json", report)
    print(f"[eval] Wrote {out_dir / 'stage2_eval.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 SSL projector factorizations (train / eval).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument(
            "--suite",
            choices=[
                "canary",
                "stage2_dim_batch",
                "stage2_mlp_norm",
                "stage2_sigreg_diag",
                "stage4_ood_bge",
                "stage4_scratch_text384",
                "p1b_bge",
                "p1b_scr384",
                "fisher_rao_scr384",
            ],
            required=True,
        )
        p.add_argument("--dataset-v2", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--sigreg-lamb-b128", type=float, default=0.05)
        p.add_argument("--only-ids", default="")
        p.add_argument("--min-free-gib", type=float, default=5.0)
        p.add_argument("--interrupt-after-step", type=int, default=0)
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--smoke", action="store_true")

    args = parser.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()

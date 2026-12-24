"""Reproducible diagnostics for Text SSL on the synthetic text benchmark.

Covers three targeted diagnostic suites on the pinned synthetic text benchmark
(langotime/stable-ssl-losses-text):
  1. ``grad_conflict``: BN vs. LN backbone Layer-12 gradient conflict
     (L12 rho, cosine, invariance descent S_inv = 1 + rho * cos, projector tan_r)
     plus projector regularizer-gradient Monte Carlo slice-count NSR sweep
     (M in {256, 1024, 4096}).
  2. ``ccpr_low_p``: Lowering CC-PR exponent p < 0.5 vs. keeping p = 0.5 with
     batch-aware floor="exact_b1" at small batch (B = 32, LN).
  3. ``sg_views``: Shared Gaussianization on scratch LN B = 32 across
     2 global views, 8 global views, and 2 global + 6 local views.

Note: Interrupted arms restart from step 1 on ``--resume``; completed arms are
reused only when their configuration and dataset fingerprint match exactly.

Usage:
  python -m benchmarks.examples.text_diagnostics --smoke --output /tmp/text-diag-smoke
  python -m benchmarks.examples.text_diagnostics --dataset "$DATASET" --output /tmp/text-diag
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.common.runtime import (
    collect_environment_metadata,
    compute_rankme_and_pr,
    seed_everything,
)
from benchmarks.text.model import (
    HistoricalHalfRangeSIGRegLoss,
    TextJEPAEncoder,
    TextModelConfig,
    build_text_encoder,
)
from benchmarks.text.train_and_eval import (
    _encode_texts,
    _make_synthetic_smoke_corpus,
    _sample_cropped_token_views,
    _simple_hash_tokenize,
)
from losses import build_loss
from losses._common import (
    autocast_device_type,
    ep_quadrature,
    ep_u_statistic,
    get_standard_normal_quantiles,
    mse_view_invariance,
    spherical_positive_coherence,
)
from losses.spherical import _unbiased_m2_per_view, resolve_cc_floor


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _config_fingerprint(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@contextlib.contextmanager
def _freeze_bn_running_stats(module: torch.nn.Module) -> Iterator[None]:
    """Use training batch stats in BN layers without mutating running buffers."""
    saved: list[tuple[torch.nn.modules.batchnorm._BatchNorm, bool]] = []
    for sub in module.modules():
        if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
            saved.append((sub, bool(sub.track_running_stats)))
            sub.track_running_stats = False
    try:
        yield
    finally:
        for sub, orig in saved:
            sub.track_running_stats = orig


@contextlib.contextmanager
def _no_tf32_fp32() -> Iterator[None]:
    """Disable TF32 matmul during exact fp32 diagnostic gradient probes."""
    if not torch.cuda.is_available():
        yield
        return
    prev_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _l12_params(encoder: TextJEPAEncoder) -> list[torch.nn.Parameter]:
    """Return parameters of the final transformer block."""
    if encoder.cfg.mode == "micro_smoke":
        return [p for p in encoder.backbone.layers[-1].parameters() if p.requires_grad]
    return [
        p
        for p in encoder.backbone.encoder.layer[-1].parameters()
        if p.requires_grad
    ]


def _flatten_grads(
    grads: tuple[torch.Tensor | None, ...], params: list[torch.nn.Parameter]
) -> torch.Tensor:
    parts = [
        (torch.zeros_like(p) if g is None else g).detach().float().reshape(-1)
        for g, p in zip(grads, params, strict=True)
    ]
    return torch.cat(parts)


def _split_loss_terms(
    loss_name: str,
    loss_kwargs: dict[str, Any],
    views: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute exact (L_inv, L_reg, extra) whose sum matches criterion(views)."""
    v_cnt, bsz, dim = views.shape
    z = views.float()
    n_global = loss_kwargs.get("n_global")
    n_g = v_cnt if n_global is None else min(int(n_global), v_cnt)

    if loss_name in ("sigreg", "historical_sigreg_half_range"):
        lamb = float(loss_kwargs.get("lamb", 0.02 if loss_name == "sigreg" else 0.5))
        num_slices = int(loss_kwargs.get("num_slices", 1024))
        num_knots = int(loss_kwargs.get("num_knots", 17))
        t_max = float(loss_kwargs.get("t_max", 3.0))
        inv_mse = mse_view_invariance(z, n_global=n_g)

        knots, phi, weights = ep_quadrature(
            num_knots,
            t_max,
            symmetric=(loss_name == "sigreg"),
            dtype=torch.float32,
            device=z.device,
        )
        dirs = torch.randn(
            dim, num_slices, device=z.device, dtype=torch.float32, generator=generator
        )
        if loss_name == "sigreg":
            dirs = F.normalize(dirs, dim=0, eps=1e-8)
        else:
            dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-12)

        ep_terms = []
        for v in range(v_cnt):
            proj = z[v] @ dirs
            angles = proj.unsqueeze(-1) * knots.view(1, 1, -1)
            cos_m = torch.cos(angles).mean(dim=0)
            sin_m = torch.sin(angles).mean(dim=0)
            err = (cos_m - phi.view(1, -1)).square() + sin_m.square()
            ep_terms.append(float(bsz) * (err * weights.view(1, -1)).sum(dim=-1).mean())
        reg_term = torch.stack(ep_terms).mean()
        return (1.0 - lamb) * inv_mse, lamb * reg_term, {}

    eps = float(loss_kwargs.get("eps", 1e-6))
    p_exp = float(loss_kwargs.get("p", 0.5))
    u = F.normalize(z, dim=-1, eps=eps)
    i_inv_safe, i_inv_raw = spherical_positive_coherence(u, n_global=n_g, eps=eps)
    l_inv = -torch.log(i_inv_safe)

    if loss_name == "cc_pr":
        floor_spec = loss_kwargs.get("floor", "exact_b1")
        f_val = resolve_cc_floor(floor_spec, batch_size=bsz, dim=dim)
        m2_per_view = _unbiased_m2_per_view(u)
        return (
            l_inv,
            p_exp * torch.log(m2_per_view + f_val).mean(),
            {"i_inv_raw": float(i_inv_raw.detach().item())},
        )

    log_eps = float(loss_kwargs.get("log_eps", 0.01))
    num_slices = int(loss_kwargs.get("num_slices", 1024))
    x = u * math.sqrt(float(dim))

    if loss_name == "spherical_log_sigreg":
        num_knots = int(loss_kwargs.get("num_knots", 17))
        t_max = float(loss_kwargs.get("t_max", 3.0))
        knots, phi, weights = ep_quadrature(
            num_knots,
            t_max,
            symmetric=False,
            dtype=torch.float32,
            device=z.device,
        )
        reg_vals = []
        clamped = 0
        for v in range(v_cnt):
            d_v = F.normalize(
                torch.randn(
                    dim, num_slices, device=z.device, dtype=torch.float32, generator=generator
                ),
                dim=0,
                eps=1e-8,
            )
            angles = (x[v] @ d_v).unsqueeze(-1) * knots
            ep_raw = (ep_u_statistic(angles, phi) @ weights).mean()
            if float(ep_raw.detach().item()) <= 0.0:
                clamped += 1
            ep_v = ep_raw.clamp_min(0.0)
            reg_vals.append(torch.log(ep_v + log_eps))
        return (
            l_inv,
            p_exp * torch.stack(reg_vals).mean(),
            {
                "i_inv_raw": float(i_inv_raw.detach().item()),
                "ep_clamp_rate": float(clamped) / float(v_cnt),
            },
        )

    if loss_name == "spherical_log_swd":
        target = get_standard_normal_quantiles(bsz, z.device)[:, None]
        reg_vals = []
        for v in range(v_cnt):
            d_v = F.normalize(
                torch.randn(
                    dim, num_slices, device=z.device, dtype=torch.float32, generator=generator
                ),
                dim=0,
                eps=1e-8,
            )
            proj_sorted = (x[v] @ d_v).sort(dim=-2).values
            swd_v = (proj_sorted - target).square().mean()
            reg_vals.append(torch.log(swd_v + log_eps))
        return (
            l_inv,
            p_exp * torch.stack(reg_vals).mean(),
            {"i_inv_raw": float(i_inv_raw.detach().item())},
        )

    raise ValueError(f"Unsupported loss_name for split diagnostics: {loss_name}")


def _tangent_proj(g: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    u = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return g - (g * u).sum(dim=-1, keepdim=True) * u


def _safe_div(num: float, den: float, tol: float = 1e-12) -> float | None:
    if not (math.isfinite(num) and math.isfinite(den)) or abs(den) <= tol:
        return None
    return num / den


def _measure_grad_conflict(
    encoder: TextJEPAEncoder,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    n_views: int,
    batch_size: int,
    loss_name: str,
    loss_kwargs: dict[str, Any],
    probe_seed: int,
) -> tuple[dict[str, float | None], torch.Tensor]:
    """Measure projector tan_r and backbone L12 gradient conflict without mutating BN/RNG.

    Returns ``(metrics_dict, detached_views_fp32)`` so downstream slice-NSR reuses
    the exact same detached projections and dropout mask.
    """
    params = _l12_params(encoder)
    dev_type = autocast_device_type(input_ids)
    fork_devices = [input_ids.device] if input_ids.device.type == "cuda" else []
    gen = torch.Generator(device=input_ids.device).manual_seed(probe_seed)

    with (
        torch.random.fork_rng(devices=fork_devices),
        _freeze_bn_running_stats(encoder),
        _no_tf32_fp32(),
        torch.amp.autocast(device_type=dev_type, enabled=False),
    ):
        torch.manual_seed(probe_seed)
        if input_ids.device.type == "cuda":
            torch.cuda.manual_seed(probe_seed)
        _, proj = encoder(input_ids, attn_mask)
        views = proj.float().view(n_views, batch_size, encoder.proj_dim)
        l_inv, l_reg, extra = _split_loss_terms(
            loss_name, loss_kwargs, views, generator=gen
        )
        g_inv_all = torch.autograd.grad(
            l_inv, [views, *params], retain_graph=True, allow_unused=True
        )
        g_reg_all = torch.autograd.grad(
            l_reg, [views, *params], retain_graph=False, allow_unused=True
        )

    g_inv_z = g_inv_all[0].detach().float()
    g_reg_z = g_reg_all[0].detach().float()
    z_det = views.detach().float()
    tan_inv = float(_tangent_proj(g_inv_z, z_det).norm().item())
    tan_reg = float(_tangent_proj(g_reg_z, z_det).norm().item())
    inv_z_norm = float(g_inv_z.norm().item())
    reg_z_norm = float(g_reg_z.norm().item())

    g_inv_l12 = _flatten_grads(g_inv_all[1:], params)
    g_reg_l12 = _flatten_grads(g_reg_all[1:], params)
    n_inv = float(g_inv_l12.norm().item())
    n_reg = float(g_reg_l12.norm().item())
    dot = float(torch.dot(g_inv_l12, g_reg_l12).item())

    rho = _safe_div(n_reg, n_inv)
    cos = _safe_div(dot, n_inv * n_reg)
    s_inv = None if n_inv <= 1e-12 else (1.0 + dot / (n_inv * n_inv))

    metrics: dict[str, float | None] = {
        "proj_tan_r": _safe_div(tan_reg, tan_inv),
        "proj_full_r": _safe_div(reg_z_norm, inv_z_norm),
        "proj_tan_inv_norm": tan_inv,
        "proj_tan_reg_norm": tan_reg,
        "l12_rho": rho,
        "l12_cos": cos,
        "l12_s_inv": s_inv,
        "l12_inv_norm": n_inv,
        "l12_reg_norm": n_reg,
        "l_inv": float(l_inv.detach().item()),
        "l_reg": float(l_reg.detach().item()),
        **extra,
    }
    return metrics, z_det


def _measure_slice_nsr(
    z_base: torch.Tensor,
    *,
    loss_name: str,
    loss_kwargs: dict[str, Any],
    slice_counts: tuple[int, ...] = (256, 1024, 4096),
    n_redraws: int = 16,
    nsr_seed: int = 7777,
) -> dict[str, dict[str, float | bool | None]]:
    """Measure projector regularizer-gradient Monte Carlo NSR across random slice redraws."""
    gen = torch.Generator(device=z_base.device).manual_seed(nsr_seed)
    dev_type = autocast_device_type(z_base)
    out: dict[str, dict[str, float | bool | None]] = {}

    with _no_tf32_fp32(), torch.amp.autocast(device_type=dev_type, enabled=False):
        for m_slices in slice_counts:
            kw = dict(loss_kwargs)
            kw["num_slices"] = int(m_slices)
            grads = []
            zero_grads = 0
            clamp_rates: list[float] = []
            for _ in range(n_redraws):
                z_var = z_base.detach().clone().requires_grad_(True)
                _, l_reg, extra = _split_loss_terms(loss_name, kw, z_var, generator=gen)
                if "ep_clamp_rate" in extra:
                    clamp_rates.append(float(extra["ep_clamp_rate"]))
                (g_z,) = torch.autograd.grad(l_reg, (z_var,))
                g_flat = g_z.detach().float().reshape(-1)
                if float(g_flat.norm().item()) <= 1e-12:
                    zero_grads += 1
                grads.append(g_flat)

            stack = torch.stack(grads, dim=0)  # (R, V*B*D)
            mean_g = stack.mean(dim=0)
            diffs = stack - mean_g.unsqueeze(0)
            var_sum = float(diffs.square().sum(dim=1).mean().item()) * (
                float(n_redraws) / max(n_redraws - 1, 1)
            )
            sig_sq_raw = float(mean_g.square().sum().item())
            sig_sq_unb = sig_sq_raw - var_sum / float(n_redraws)
            unresolved = sig_sq_unb <= 1e-18

            nsr_raw = _safe_div(var_sum, sig_sq_raw, tol=1e-18)
            nsr_unb = None if unresolved else (var_sum / sig_sq_unb)
            entry: dict[str, float | bool | None] = {
                "nsr_var_ratio_raw": nsr_raw,
                "nsr_std_ratio_raw": None if nsr_raw is None else math.sqrt(nsr_raw),
                "nsr_var_ratio_unb": nsr_unb,
                "nsr_std_ratio_unb": None if nsr_unb is None else math.sqrt(nsr_unb),
                "unresolved": unresolved,
                "mean_grad_norm": math.sqrt(max(sig_sq_raw, 0.0)),
                "zero_grad_frac": float(zero_grads) / float(n_redraws),
            }
            if clamp_rates:
                entry["mean_ep_clamp_rate"] = float(sum(clamp_rates) / len(clamp_rates))
            out[str(m_slices)] = entry
    return out


def _measure_grad_conflict_multi_batch(
    encoder: TextJEPAEncoder,
    data: dict[str, Any],
    *,
    batch_size: int,
    n_views: int,
    n_global_views: int,
    loss_name: str,
    loss_kwargs: dict[str, Any],
    n_batches: int,
    probe_seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Average L12 gradient conflict over ``n_batches`` fresh SSL batches without mutating BN/RNG."""
    probe_rng = np.random.default_rng(probe_seed)
    per_batch: list[dict[str, float | None]] = []
    first_z_det: torch.Tensor | None = None
    for b_idx in range(n_batches):
        ids, mask = _sample_batch(
            data,
            batch_size=batch_size,
            n_views=n_views,
            n_global_views=n_global_views,
            gscale=(0.5, 1.0),
            lscale=(0.15, 0.5),
            mask_ratio=0.15,
            max_length=encoder.cfg.max_length,
            vocab_size=encoder.cfg.vocab_size,
            rng=probe_rng,
        )
        ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        m, z_det = _measure_grad_conflict(
            encoder,
            ids,
            mask,
            n_views=n_views,
            batch_size=batch_size,
            loss_name=loss_name,
            loss_kwargs=loss_kwargs,
            probe_seed=probe_seed + b_idx * 97,
        )
        per_batch.append(m)
        if first_z_det is None:
            first_z_det = z_det

    def _agg(key: str) -> tuple[float | None, float | None]:
        vals = [float(x[key]) for x in per_batch if x.get(key) is not None]
        if not vals:
            return None, None
        arr = np.asarray(vals, dtype=np.float64)
        return float(arr.mean()), float(np.median(arr))

    summary: dict[str, Any] = {"n_probe_batches": n_batches, "per_batch": per_batch}
    for key in (
        "proj_tan_r",
        "proj_full_r",
        "l12_rho",
        "l12_cos",
        "l12_s_inv",
        "l12_inv_norm",
        "l12_reg_norm",
        "ep_clamp_rate",
    ):
        mean_v, med_v = _agg(key)
        if mean_v is not None or key in ("proj_tan_r", "l12_rho", "l12_cos", "l12_s_inv"):
            summary[key] = mean_v
            summary[f"{key}_median"] = med_v
    assert first_z_det is not None
    return summary, first_z_det


@torch.no_grad()
def _encode_bb_and_proj(
    encoder: TextJEPAEncoder,
    texts: list[str],
    *,
    tokenizer: Any | None,
    device: torch.device,
    batch_size: int = 128,
    max_length: int | None = None,
    use_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    was_training = encoder.training
    encoder.eval()
    eff_max_len = int(encoder.cfg.max_length if max_length is None else max_length)
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    bb_list, pr_list = [], []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        if tokenizer is None:
            ids, mask = _simple_hash_tokenize(
                chunk, vocab_size=encoder.cfg.vocab_size, max_length=eff_max_len
            )
        else:
            tok = tokenizer(
                chunk, padding=True, truncation=True, max_length=eff_max_len, return_tensors="pt"
            )
            ids, mask = tok["input_ids"], tok["attention_mask"]
        ids, mask = ids.to(device), mask.to(device)
        with torch.amp.autocast(device_type=autocast_device_type(ids), dtype=torch.bfloat16, enabled=amp_enabled):
            bb, pr = encoder(ids, mask)
        bb_list.append(bb.float().cpu().numpy())
        pr_list.append(pr.float().cpu().numpy())
    if was_training:
        encoder.train()
    return np.concatenate(bb_list, axis=0), np.concatenate(pr_list, axis=0)


def _compute_m2_times_d(proj_np: np.ndarray) -> float:
    x = torch.from_numpy(proj_np).double()
    u = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    b, d = u.shape
    gram = u @ u.T
    sum_sq = (gram * gram).sum() - (u * u).sum(dim=-1).pow(2).sum()
    m2 = float((sum_sq / float(b * (b - 1))).item())
    return m2 * float(d)


def _prepare_data(
    dataset_dir: Path | None, *, smoke: bool, offline: bool
) -> dict[str, Any]:
    if smoke:
        rows = _make_synthetic_smoke_corpus(n_items=64, n_views=8, seed=42)
        eval_texts = [r["views"][0] for r in _make_synthetic_smoke_corpus(n_items=32, n_views=2, seed=141)]
        return {
            "manifest_sha256": "smoke",
            "rows": rows,
            "tokenized": None,
            "tokenizer": None,
            "eval_texts": eval_texts,
            "groups": None,
            "anchors": None,
        }
    from transformers import AutoTokenizer

    from benchmarks.text.dataset import MANIFEST_SHA256, load_dataset

    assert dataset_dir is not None
    groups, anchors = load_dataset(dataset_dir)
    rows = [{"views": r["views"]} for r in groups["ssl"]]
    tokenizer = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-uncased",
        revision="86b5e0934494bd15c9632b12f734a8a67f723594",
        local_files_only=offline,
    )
    flat_all: list[str] = []
    counts: list[int] = []
    for r in rows:
        vs = r["views"]
        counts.append(len(vs))
        flat_all.extend(vs)
    enc_all = tokenizer(
        flat_all, add_special_tokens=False, truncation=True, max_length=126
    )["input_ids"]
    tokenized: list[list[list[int]]] = []
    pos = 0
    for cnt in counts:
        tokenized.append(enc_all[pos : pos + cnt])
        pos += cnt
    eval_texts = [r["views"][0] for r in groups["val"]]
    return {
        "manifest_sha256": MANIFEST_SHA256,
        "rows": rows,
        "tokenized": tokenized,
        "tokenizer": tokenizer,
        "eval_texts": eval_texts,
        "groups": groups,
        "anchors": anchors,
    }


def _sample_batch(
    data: dict[str, Any],
    *,
    batch_size: int,
    n_views: int,
    n_global_views: int,
    gscale: tuple[float, float],
    lscale: tuple[float, float],
    mask_ratio: float,
    max_length: int,
    vocab_size: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = data["rows"]
    idx = rng.integers(0, len(rows), size=batch_size)
    if data["tokenizer"] is None:
        flat_texts = [rows[int(i)]["views"][v % len(rows[int(i)]["views"])] for v in range(n_views) for i in idx]
        return _simple_hash_tokenize(flat_texts, vocab_size=vocab_size, max_length=max_length)
    tok = data["tokenizer"]
    return _sample_cropped_token_views(
        data["tokenized"],
        idx,
        n_views=n_views,
        n_global=n_global_views,
        gscale=gscale,
        lscale=lscale,
        mask_ratio=mask_ratio,
        cls_id=int(tok.cls_token_id),
        sep_id=int(tok.sep_token_id),
        mask_id=int(tok.mask_token_id),
        pad_id=int(tok.pad_token_id),
        max_length=max_length,
        rng=rng,
    )


def _eval_paired_r10(
    encoder: TextJEPAEncoder,
    data: dict[str, Any],
    *,
    device: torch.device,
    use_bf16: bool,
    eval_test: bool = False,
    credits_path: Path | None = None,
) -> dict[str, Any]:
    """Single-pass paired evaluation (val-only by default) with extended-grid sensitivity."""
    if data["groups"] is None:
        return {}
    from benchmarks.text.paired import evaluate

    def encode(texts: list[str]) -> np.ndarray:
        return _encode_texts(
            encoder,
            texts,
            tokenizer=data["tokenizer"],
            device=device,
            max_length=encoder.cfg.max_length,
            use_bf16=use_bf16,
        )

    res = evaluate(data["groups"], data["anchors"], encode, test=eval_test, sensitivity=True)
    split_tag = "test" if eval_test else "val"
    t2m = res["technical_to_mantis"]
    t2p = res["technical_to_plain"]
    out: dict[str, Any] = {
        "eval_split": split_tag,
        f"{split_tag}_tech_to_mantis_r10": float(t2m["r_at_10"]),
        f"{split_tag}_tech_to_mantis_familiar_r10": float(t2m["familiar"]["r_at_10"]),
        f"{split_tag}_tech_to_mantis_novel_r10": float(t2m["novel"]["r_at_10"]),
        "tech_to_mantis_val_r10": float(t2m["val_r_at_10"]),
        "tech_to_mantis_alpha": float(t2m["alpha"]),
        f"{split_tag}_tech_to_plain_r10": float(t2p["r_at_10"]),
    }
    ext = res.get("technical_to_mantis_extended")
    if ext is not None:
        out[f"{split_tag}_tech_to_mantis_ext_r10"] = float(ext["r_at_10"])
        out["tech_to_mantis_ext_alpha"] = float(ext["alpha"])
        out["tech_to_mantis_ext_boundary"] = bool(ext.get("boundary", False))
    if credits_path is not None:
        arrays: dict[str, np.ndarray] = {}
        if "credit_at_10" in t2m:
            arrays["technical_to_mantis_credit_at_10"] = np.asarray(t2m["credit_at_10"], dtype=np.float32)
        if ext is not None and "credit_at_10" in ext:
            arrays["technical_to_mantis_extended_credit_at_10"] = np.asarray(ext["credit_at_10"], dtype=np.float32)
        if "credit_at_10" in t2p:
            arrays["technical_to_plain_credit_at_10"] = np.asarray(t2p["credit_at_10"], dtype=np.float32)
        if arrays:
            credits_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(credits_path, **arrays)
            out["credits_file"] = credits_path.name
    return out


def _build_criterion(loss_name: str, loss_kwargs: dict[str, Any], device: torch.device) -> torch.nn.Module:
    if loss_name == "historical_sigreg_half_range":
        return HistoricalHalfRangeSIGRegLoss(**loss_kwargs).to(device)
    return build_loss(loss_name, **loss_kwargs).to(device)


def _make_encoder_and_opt(
    *,
    model_mode: str,
    proj_norm: str,
    proj_out_dim: int,
    offline: bool,
    device: torch.device,
    smoke: bool,
) -> tuple[TextJEPAEncoder, torch.optim.AdamW, float, float, float]:
    if smoke:
        cfg = TextModelConfig(
            mode="micro_smoke",
            proj_hidden_dim=128,
            proj_out_dim=min(proj_out_dim, 64),
            proj_layers=3,
            proj_norm=proj_norm,
            pooling="cls",
            vocab_size=256,
            max_length=32,
        )
        bb_lr, lr, wd, warmup_frac = 3e-4, 1e-3, 1e-2, 0.1
    else:
        cfg = TextModelConfig(
            mode=model_mode,
            init_revision="86b5e0934494bd15c9632b12f734a8a67f723594",
            local_files_only=offline,
            proj_hidden_dim=2048,
            proj_out_dim=proj_out_dim,
            proj_layers=3,
            proj_norm=proj_norm,
            pooling="cls",
        )
        if model_mode == "scratch_small":
            bb_lr, lr, wd, warmup_frac = 3e-4, 3e-4, 5e-2, 0.10
        else:
            bb_lr, lr, wd, warmup_frac = 5e-5, 1e-3, 1e-2, 0.05

    encoder = build_text_encoder(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder.backbone.parameters(), "lr": bb_lr, "weight_decay": wd},
            {"params": encoder.projector.parameters(), "lr": lr, "weight_decay": wd},
        ]
    )
    return encoder, optimizer, bb_lr, lr, warmup_frac


def _lr_scale(step: int, steps: int, warmup_frac: float) -> float:
    warmup = max(1, int(warmup_frac * steps))
    if step <= warmup:
        return step / warmup
    return 0.05 + 0.95 * 0.5 * (
        1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
    )


def _try_resume(run_file: Path, expected_sha: str, run_key: str) -> dict[str, Any] | None:
    if not run_file.exists():
        return None
    saved = json.loads(run_file.read_text())
    if saved.get("config_sha256") != expected_sha:
        raise ValueError(
            f"Resume config mismatch for {run_key}: saved={saved.get('config_sha256')} "
            f"!= expected={expected_sha}. Use a fresh --output directory."
        )
    if saved.get("status") != "ok":
        return None
    return saved


def run_suite_grad_conflict(
    data: dict[str, Any],
    out_dir: Path,
    *,
    device: torch.device,
    offline: bool,
    smoke: bool,
    resume: bool,
    eval_test: bool,
    seed_filter: set[int] | None,
) -> dict[str, Any]:
    """Suite 1: BN vs. LN L12 gradient conflict + projector reg-grad slice-count NSR."""
    steps = 10 if smoke else 500
    probe_steps = (5, 10) if smoke else (100, 300, 500)
    batch_size = 16 if smoke else 128
    n_views = 4 if smoke else 8
    n_global = 2
    seeds = [s for s in ((42,) if smoke else (42, 43)) if seed_filter is None or s in seed_filter]
    n_probe_batches = 2 if smoke else 8
    nsr_slices = (16, 32) if smoke else (256, 1024, 4096)
    nsr_redraws = 8 if smoke else 64
    amp_enabled = device.type == "cuda"

    arms: list[tuple[str, str, dict[str, Any]]] = [
        ("sigreg_sym", "sigreg", {"lamb": 0.02, "num_slices": 1024, "n_global": n_global}),
        ("sigreg_half", "historical_sigreg_half_range", {"lamb": 0.5, "num_slices": 1024, "n_global": n_global}),
        ("sph_log_sigreg", "spherical_log_sigreg", {"p": 0.5, "log_eps": 0.01, "num_slices": 1024, "n_global": n_global}),
        ("sph_log_swd", "spherical_log_swd", {"p": 0.5, "log_eps": 0.01, "num_slices": 1024, "n_global": n_global}),
        ("cc_pr_exact_b1", "cc_pr", {"p": 0.5, "floor": "exact_b1", "n_global": n_global}),
    ]
    if smoke:
        arms = [
            ("sigreg_half", "historical_sigreg_half_range", {"lamb": 0.5, "num_slices": 32, "n_global": n_global}),
            ("sph_log_sigreg", "spherical_log_sigreg", {"p": 0.5, "log_eps": 0.01, "num_slices": 32, "n_global": n_global}),
            ("sph_log_swd", "spherical_log_swd", {"p": 0.5, "log_eps": 0.01, "num_slices": 32, "n_global": n_global}),
            ("cc_pr_exact_b1", "cc_pr", {"p": 0.5, "floor": "exact_b1", "n_global": n_global}),
        ]

    suite_dir = out_dir / "grad_conflict"
    suite_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for label, loss_name, loss_kwargs in arms:
        for norm in ("batch", "layer"):
            for seed in seeds:
                run_key = f"{label}_{norm}_s{seed}"
                run_file = suite_dir / f"{run_key}.json"
                cfg_sig = _config_fingerprint(
                    {
                        "suite": "grad_conflict",
                        "smoke": smoke,
                        "manifest": data["manifest_sha256"],
                        "loss_name": loss_name,
                        "loss_kwargs": loss_kwargs,
                        "proj_norm": norm,
                        "seed": seed,
                        "steps": steps,
                        "probe_steps": list(probe_steps),
                        "n_probe_batches": n_probe_batches,
                        "batch_size": batch_size,
                        "n_views": n_views,
                        "n_global": n_global,
                        "nsr_slices": list(nsr_slices),
                        "nsr_redraws": nsr_redraws,
                        "eval_test": eval_test,
                    }
                )
                if resume:
                    cached = _try_resume(run_file, cfg_sig, run_key)
                    if cached is not None:
                        results[run_key] = cached
                        print(f"[grad_conflict] resume {run_key}", flush=True)
                        continue

                t0 = time.time()
                seed_everything(seed)
                encoder, optimizer, bb_lr, lr, warmup_frac = _make_encoder_and_opt(
                    model_mode="warm_base",
                    proj_norm=norm,
                    proj_out_dim=256,
                    offline=offline,
                    device=device,
                    smoke=smoke,
                )
                criterion = _build_criterion(loss_name, loss_kwargs, device)
                rng = np.random.default_rng(seed + 1000)
                clipped = 0
                history: dict[str, dict[str, Any]] = {}
                nsr_res: dict[str, Any] = {}
                encoder.train()

                try:
                    for step in range(1, steps + 1):
                        sc = _lr_scale(step, steps, warmup_frac)
                        optimizer.param_groups[0]["lr"] = bb_lr * sc
                        optimizer.param_groups[1]["lr"] = lr * sc
                        ids, mask = _sample_batch(
                            data,
                            batch_size=batch_size,
                            n_views=n_views,
                            n_global_views=n_global,
                            gscale=(0.5, 1.0),
                            lscale=(0.15, 0.5),
                            mask_ratio=0.15,
                            max_length=encoder.cfg.max_length,
                            vocab_size=encoder.cfg.vocab_size,
                            rng=rng,
                        )
                        ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)

                        if step in probe_steps:
                            optimizer.zero_grad(set_to_none=True)
                            probe_metrics, z_det = _measure_grad_conflict_multi_batch(
                                encoder,
                                data,
                                batch_size=batch_size,
                                n_views=n_views,
                                n_global_views=n_global,
                                loss_name=loss_name,
                                loss_kwargs=loss_kwargs,
                                n_batches=n_probe_batches,
                                probe_seed=seed * 10000 + step,
                                device=device,
                            )
                            history[str(step)] = probe_metrics
                            if step == steps and loss_name in (
                                "sigreg",
                                "historical_sigreg_half_range",
                                "spherical_log_sigreg",
                                "spherical_log_swd",
                            ):
                                nsr_res = _measure_slice_nsr(
                                    z_det,
                                    loss_name=loss_name,
                                    loss_kwargs=loss_kwargs,
                                    slice_counts=nsr_slices,
                                    n_redraws=nsr_redraws,
                                    nsr_seed=seed * 10000 + step + 999,
                                )

                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast(
                            device_type=autocast_device_type(ids),
                            dtype=torch.bfloat16,
                            enabled=amp_enabled,
                        ):
                            _, proj = encoder(ids, mask)
                        views = proj.view(n_views, batch_size, encoder.proj_dim)
                        loss = criterion(views)
                        loss.backward()
                        gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0))
                        if gn > 1.0:
                            clipped += 1
                        optimizer.step()

                    bb_e, pr_e = _encode_bb_and_proj(
                        encoder, data["eval_texts"], tokenizer=data["tokenizer"], device=device, use_bf16=amp_enabled
                    )
                    bb_geom = compute_rankme_and_pr(bb_e)
                    pr_geom = compute_rankme_and_pr(pr_e)
                    paired_scores = _eval_paired_r10(
                        encoder,
                        data,
                        device=device,
                        use_bf16=amp_enabled,
                        eval_test=eval_test,
                        credits_path=suite_dir / f"{run_key}_credits.npz",
                    )

                    rec = {
                        "status": "ok",
                        "config_sha256": cfg_sig,
                        "run_key": run_key,
                        "loss_name": loss_name,
                        "loss_kwargs": loss_kwargs,
                        "proj_norm": norm,
                        "seed": seed,
                        "steps": steps,
                        "batch_size": batch_size,
                        "n_views": n_views,
                        "n_global_views": n_global,
                        "clip_rate": clipped / max(1, steps),
                        "history": history,
                        "proj_reg_grad_nsr": nsr_res,
                        "bb_rankme": float(bb_geom["rankme"]),
                        "proj_rankme": float(pr_geom["rankme"]),
                        "proj_pr_c": float(pr_geom["pr_c"]),
                        **paired_scores,
                        "wall_sec": round(time.time() - t0, 2),
                    }
                    _atomic_write_json(run_file, rec)
                    results[run_key] = rec
                    last = history[str(steps)]
                    print(
                        f"[grad_conflict] {run_key}: L12_rho={last['l12_rho']} "
                        f"L12_cos={last['l12_cos']} S_inv={last['l12_s_inv']} "
                        f"tan_r={last['proj_tan_r']} clip={rec['clip_rate']:.2f} "
                        f"({rec['wall_sec']}s)",
                        flush=True,
                    )
                except Exception as exc:
                    rec = {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "config_sha256": cfg_sig,
                        "run_key": run_key,
                        "wall_sec": round(time.time() - t0, 2),
                    }
                    _atomic_write_json(run_file, rec)
                    results[run_key] = rec
                    print(f"[grad_conflict] FAILED {run_key}: {rec['error']}", flush=True)

    _atomic_write_json(out_dir / "diag1_grad_conflict.json", {"suite": "grad_conflict", "runs": results})
    return results


def run_suite_ccpr_low_p(
    data: dict[str, Any],
    out_dir: Path,
    *,
    device: torch.device,
    offline: bool,
    smoke: bool,
    resume: bool,
    eval_test: bool,
    seed_filter: set[int] | None,
) -> dict[str, Any]:
    """Suite 2: CC-PR lowering p < 0.5 vs. keeping p = 0.5 + exact_b1 at B = 32, LN."""
    steps = 10 if smoke else 1000
    probe_steps = (5, 10) if smoke else (100, 300, 500, 1000)
    batch_size = 16 if smoke else 32
    n_views = 4 if smoke else 8
    n_global = 2
    seeds = [s for s in ((42,) if smoke else (42, 43)) if seed_filter is None or s in seed_filter]
    amp_enabled = device.type == "cuda"

    arms: list[tuple[str, str, int, float, str]] = [
        ("warm_d256_p05_exactb1", "warm_base", 256, 0.5, "exact_b1"),
        ("warm_d256_p05_invd", "warm_base", 256, 0.5, "inv_d"),
        ("warm_d256_p0177_invd", "warm_base", 256, 0.177, "inv_d"),
        ("warm_d256_p0177_exactb1", "warm_base", 256, 0.177, "exact_b1"),
        ("warm_d1024_p05_exactb1", "warm_base", 1024, 0.5, "exact_b1"),
        ("warm_d1024_p05_invd", "warm_base", 1024, 0.5, "inv_d"),
        ("warm_d1024_p0088_invd", "warm_base", 1024, 0.088, "inv_d"),
        ("warm_d1024_p0088_exactb1", "warm_base", 1024, 0.088, "exact_b1"),
        ("scratch_d256_p05_exactb1", "scratch_small", 256, 0.5, "exact_b1"),
        ("scratch_d256_p05_invd", "scratch_small", 256, 0.5, "inv_d"),
        ("scratch_d256_p0177_invd", "scratch_small", 256, 0.177, "inv_d"),
        ("scratch_d256_p0177_exactb1", "scratch_small", 256, 0.177, "exact_b1"),
    ]
    if smoke:
        arms = [
            ("warm_d64_p05_exactb1", "warm_base", 64, 0.5, "exact_b1"),
            ("warm_d64_p0177_invd", "warm_base", 64, 0.177, "inv_d"),
        ]

    suite_dir = out_dir / "ccpr_low_p"
    suite_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for label, model_mode, proj_dim, p_val, floor_name in arms:
        for seed in seeds:
            run_key = f"{label}_s{seed}"
            run_file = suite_dir / f"{run_key}.json"
            loss_kwargs = {"p": p_val, "floor": floor_name, "n_global": n_global}
            cfg_sig = _config_fingerprint(
                {
                    "suite": "ccpr_low_p",
                    "smoke": smoke,
                    "manifest": data["manifest_sha256"],
                    "model_mode": model_mode,
                    "proj_out_dim": proj_dim,
                    "loss_kwargs": loss_kwargs,
                    "seed": seed,
                    "steps": steps,
                    "probe_steps": list(probe_steps),
                    "batch_size": batch_size,
                    "n_views": n_views,
                    "n_global": n_global,
                    "eval_test": eval_test,
                }
            )
            if resume:
                cached = _try_resume(run_file, cfg_sig, run_key)
                if cached is not None:
                    results[run_key] = cached
                    print(f"[ccpr_low_p] resume {run_key}", flush=True)
                    continue

            t0 = time.time()
            seed_everything(seed)
            encoder, optimizer, bb_lr, lr, warmup_frac = _make_encoder_and_opt(
                model_mode=model_mode,
                proj_norm="layer",
                proj_out_dim=proj_dim,
                offline=offline,
                device=device,
                smoke=smoke,
            )
            criterion = _build_criterion("cc_pr", loss_kwargs, device)
            rng = np.random.default_rng(seed + 1000)
            clipped = 0
            history: dict[str, dict[str, float]] = {}
            encoder.train()

            try:
                for step in range(1, steps + 1):
                    sc = _lr_scale(step, steps, warmup_frac)
                    optimizer.param_groups[0]["lr"] = bb_lr * sc
                    optimizer.param_groups[1]["lr"] = lr * sc
                    ids, mask = _sample_batch(
                        data,
                        batch_size=batch_size,
                        n_views=n_views,
                        n_global_views=n_global,
                        gscale=(0.5, 1.0),
                        lscale=(0.15, 0.5),
                        mask_ratio=0.15,
                        max_length=encoder.cfg.max_length,
                        vocab_size=encoder.cfg.vocab_size,
                        rng=rng,
                    )
                    ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=autocast_device_type(ids),
                        dtype=torch.bfloat16,
                        enabled=amp_enabled,
                    ):
                        _, proj = encoder(ids, mask)
                    views = proj.view(n_views, batch_size, encoder.proj_dim)
                    loss, metrics = criterion(views, return_metrics=True)
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0))
                    if gn > 1.0:
                        clipped += 1
                    optimizer.step()

                    if step in probe_steps:
                        bb_e, pr_e = _encode_bb_and_proj(
                            encoder, data["eval_texts"], tokenizer=data["tokenizer"], device=device, use_bf16=amp_enabled
                        )
                        bb_g = compute_rankme_and_pr(bb_e)
                        pr_g = compute_rankme_and_pr(pr_e)
                        history[str(step)] = {
                            "train_i_inv": float(metrics["i_inv"]),
                            "train_m2_times_d": float(metrics["m2_mean"]) * float(encoder.proj_dim),
                            "eval_m2_times_d": _compute_m2_times_d(pr_e),
                            "bb_rankme": float(bb_g["rankme"]),
                            "proj_rankme": float(pr_g["rankme"]),
                            "proj_pr_c": float(pr_g["pr_c"]),
                        }

                paired_scores = _eval_paired_r10(
                    encoder,
                    data,
                    device=device,
                    use_bf16=amp_enabled,
                    eval_test=eval_test,
                    credits_path=suite_dir / f"{run_key}_credits.npz",
                )
                last = history[str(steps)]
                rec = {
                    "status": "ok",
                    "config_sha256": cfg_sig,
                    "run_key": run_key,
                    "model_mode": model_mode,
                    "proj_out_dim": encoder.proj_dim,
                    "p": p_val,
                    "floor": floor_name,
                    "seed": seed,
                    "steps": steps,
                    "batch_size": batch_size,
                    "clip_rate": clipped / max(1, steps),
                    "history": history,
                    "final_proj_rankme": last["proj_rankme"],
                    "final_proj_pr_c": last["proj_pr_c"],
                    "final_bb_rankme": last["bb_rankme"],
                    "final_eval_m2_times_d": last["eval_m2_times_d"],
                    **paired_scores,
                    "wall_sec": round(time.time() - t0, 2),
                }
                _atomic_write_json(run_file, rec)
                results[run_key] = rec
                r10_key = "test_tech_to_mantis_r10" if eval_test else "val_tech_to_mantis_r10"
                print(
                    f"[ccpr_low_p] {run_key}: proj_PR_c={last['proj_pr_c']:.2f} "
                    f"proj_RM={last['proj_rankme']:.2f} M2*D={last['eval_m2_times_d']:.2f} "
                    f"{r10_key}={rec.get(r10_key, float('nan')):.4f} ({rec['wall_sec']}s)",
                    flush=True,
                )
            except Exception as exc:
                rec = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "config_sha256": cfg_sig,
                    "run_key": run_key,
                    "wall_sec": round(time.time() - t0, 2),
                }
                _atomic_write_json(run_file, rec)
                results[run_key] = rec
                print(f"[ccpr_low_p] FAILED {run_key}: {rec['error']}", flush=True)

    _atomic_write_json(out_dir / "diag2_ccpr_low_p.json", {"suite": "ccpr_low_p", "runs": results})
    return results


def run_suite_sg_views(
    data: dict[str, Any],
    out_dir: Path,
    *,
    device: torch.device,
    offline: bool,
    smoke: bool,
    resume: bool,
    eval_test: bool,
    seed_filter: set[int] | None,
) -> dict[str, Any]:
    """Suite 3: Shared Gaussianization on scratch LN B = 32 across 2g, 8g, and 2g+6l views."""
    steps = 10 if smoke else 1000
    probe_steps = (5, 10) if smoke else (50, 100, 250, 500, 1000)
    batch_size = 16 if smoke else 32
    seeds = [s for s in ((42,) if smoke else (42, 43)) if seed_filter is None or s in seed_filter]
    num_slices = 32 if smoke else 1024
    amp_enabled = device.type == "cuda"

    arms: list[tuple[str, int, int, tuple[float, float], tuple[float, float]]] = [
        ("sg_2g_0l", 2, 2, (0.5, 1.0), (0.5, 1.0)),
        ("sg_8g_0l", 8, 8, (0.5, 1.0), (0.5, 1.0)),
        ("sg_2g_6l", 8, 2, (0.5, 1.0), (0.15, 0.5)),
    ]
    if smoke:
        arms = [
            ("sg_2g_0l", 2, 2, (0.5, 1.0), (0.5, 1.0)),
            ("sg_4g_0l", 4, 4, (0.5, 1.0), (0.5, 1.0)),
        ]

    suite_dir = out_dir / "sg_views"
    suite_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for label, n_views, n_global_views, gscale, lscale in arms:
        for seed in seeds:
            run_key = f"{label}_s{seed}"
            run_file = suite_dir / f"{run_key}.json"
            cfg_sig = _config_fingerprint(
                {
                    "suite": "sg_views",
                    "smoke": smoke,
                    "manifest": data["manifest_sha256"],
                    "n_views": n_views,
                    "n_global_views": n_global_views,
                    "gscale": list(gscale),
                    "lscale": list(lscale),
                    "seed": seed,
                    "steps": steps,
                    "probe_steps": list(probe_steps),
                    "batch_size": batch_size,
                    "num_slices": num_slices,
                    "eval_test": eval_test,
                }
            )
            if resume:
                cached = _try_resume(run_file, cfg_sig, run_key)
                if cached is not None:
                    results[run_key] = cached
                    print(f"[sg_views] resume {run_key}", flush=True)
                    continue

            t0 = time.time()
            seed_everything(seed)
            encoder, optimizer, bb_lr, lr, warmup_frac = _make_encoder_and_opt(
                model_mode="scratch_small",
                proj_norm="layer",
                proj_out_dim=256,
                offline=offline,
                device=device,
                smoke=smoke,
            )
            l12_ps = _l12_params(encoder)
            criterion = _build_criterion(
                "shared_gaussianization",
                {"num_slices": num_slices, "slice_chunk_size": min(256, num_slices)},
                device,
            )
            rng = np.random.default_rng(seed + 1000)
            rad_gen = torch.Generator(device=device).manual_seed(seed + 2000)
            slc_gen = torch.Generator(device=device).manual_seed(seed + 3000)
            clipped = 0
            history: dict[str, dict[str, float]] = {}
            encoder.train()

            try:
                for step in range(1, steps + 1):
                    sc = _lr_scale(step, steps, warmup_frac)
                    optimizer.param_groups[0]["lr"] = bb_lr * sc
                    optimizer.param_groups[1]["lr"] = lr * sc
                    ids, mask = _sample_batch(
                        data,
                        batch_size=batch_size,
                        n_views=n_views,
                        n_global_views=n_global_views,
                        gscale=gscale,
                        lscale=lscale,
                        mask_ratio=0.15,
                        max_length=encoder.cfg.max_length,
                        vocab_size=encoder.cfg.vocab_size,
                        rng=rng,
                    )
                    ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(
                        device_type=autocast_device_type(ids),
                        dtype=torch.bfloat16,
                        enabled=amp_enabled,
                    ):
                        bb_h, proj = encoder(ids, mask)
                    if step in probe_steps:
                        bb_h.retain_grad()
                    views = proj.view(n_views, batch_size, encoder.proj_dim)
                    loss, metrics = criterion(
                        views,
                        return_metrics=True,
                        radius_generator=rad_gen,
                        slice_generator=slc_gen,
                    )
                    loss.backward()

                    dh_norm = 0.0
                    dh_row_mean = 0.0
                    l12_gn = 0.0
                    if step in probe_steps:
                        if bb_h.grad is not None:
                            dh_f = bb_h.grad.detach().float()
                            dh_norm = float(dh_f.norm().item())
                            dh_row_mean = float(dh_f.norm(dim=-1).mean().item())
                        l12_gn = float(
                            _flatten_grads(tuple(p.grad for p in l12_ps), l12_ps).norm().item()
                        )

                    gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0))
                    if gn > 1.0:
                        clipped += 1
                    optimizer.step()

                    if step in probe_steps:
                        with torch.no_grad():
                            z64 = views.detach().double()
                            u64 = z64 / z64.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            u_bar = u64.mean(dim=0)
                            q_mean = float(u_bar.pow(2).sum(dim=-1).mean().item())
                            rho_pair = float((n_views * q_mean - 1.0) / max(n_views - 1, 1))
                        bb_e, pr_e = _encode_bb_and_proj(
                            encoder, data["eval_texts"], tokenizer=data["tokenizer"], device=device, use_bf16=amp_enabled
                        )
                        bb_g = compute_rankme_and_pr(bb_e)
                        pr_g = compute_rankme_and_pr(pr_e)
                        history[str(step)] = {
                            "q_mean": q_mean,
                            "rho_pair": rho_pair,
                            "centroid_norm_mean": float(metrics["centroid_norm_mean"]),
                            "neg_batch_flag": float(metrics["neg_batch_flag"]),
                            "dh_grad_norm": dh_norm,
                            "dh_row_grad_norm_mean": dh_row_mean,
                            "l12_grad_norm": l12_gn,
                            "total_grad_norm": gn,
                            "bb_rankme": float(bb_g["rankme"]),
                            "proj_rankme": float(pr_g["rankme"]),
                            "proj_pr_c": float(pr_g["pr_c"]),
                        }

                paired_scores = _eval_paired_r10(
                    encoder,
                    data,
                    device=device,
                    use_bf16=amp_enabled,
                    eval_test=eval_test,
                    credits_path=suite_dir / f"{run_key}_credits.npz",
                )
                last = history[str(steps)]
                rec = {
                    "status": "ok",
                    "config_sha256": cfg_sig,
                    "run_key": run_key,
                    "n_views": n_views,
                    "n_global_views": n_global_views,
                    "gscale": list(gscale),
                    "lscale": list(lscale),
                    "seed": seed,
                    "steps": steps,
                    "batch_size": batch_size,
                    "clip_rate": clipped / max(1, steps),
                    "history": history,
                    "final_proj_rankme": last["proj_rankme"],
                    "final_bb_rankme": last["bb_rankme"],
                    "final_q_mean": last["q_mean"],
                    "final_rho_pair": last["rho_pair"],
                    "final_dh_grad_norm": last["dh_grad_norm"],
                    "final_dh_row_grad_norm_mean": last["dh_row_grad_norm_mean"],
                    "final_l12_grad_norm": last["l12_grad_norm"],
                    **paired_scores,
                    "wall_sec": round(time.time() - t0, 2),
                }
                _atomic_write_json(run_file, rec)
                results[run_key] = rec
                r10_key = "test_tech_to_mantis_r10" if eval_test else "val_tech_to_mantis_r10"
                print(
                    f"[sg_views] {run_key}: proj_RM={last['proj_rankme']:.2f} "
                    f"Q={last['q_mean']:.3f} rho={last['rho_pair']:.3f} "
                    f"dh_row={last['dh_row_grad_norm_mean']:.2e} "
                    f"{r10_key}={rec.get(r10_key, float('nan')):.4f} ({rec['wall_sec']}s)",
                    flush=True,
                )
            except Exception as exc:
                rec = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "config_sha256": cfg_sig,
                    "run_key": run_key,
                    "wall_sec": round(time.time() - t0, 2),
                }
                _atomic_write_json(run_file, rec)
                results[run_key] = rec
                print(f"[sg_views] FAILED {run_key}: {rec['error']}", flush=True)

    _atomic_write_json(out_dir / "diag3_sg_views.json", {"suite": "sg_views", "runs": results})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Text SSL targeted diagnostics on the synthetic text benchmark.")
    parser.add_argument("--dataset", type=Path, default=None, help="Verified synthetic text benchmark directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for JSON diagnostics.")
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["grad_conflict", "ccpr_low_p", "sg_views"],
        choices=["grad_conflict", "ccpr_low_p", "sg_views"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional subset of seeds (e.g. 42).")
    parser.add_argument("--eval-test", action="store_true", help="Opt in to scoring the held-out test gallery.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if not args.smoke and args.dataset is None:
        parser.error("--dataset is required unless --smoke is set")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    data = _prepare_data(args.dataset, smoke=args.smoke, offline=args.offline)
    seed_filter = set(args.seeds) if args.seeds is not None else None

    meta = {
        "suites": list(args.suites),
        "smoke": bool(args.smoke),
        "eval_test": bool(args.eval_test),
        "manifest_sha256": data["manifest_sha256"],
        "probe_precision": "fp32_no_tf32",
        "env": collect_environment_metadata(use_bf16=device.type == "cuda"),
    }
    meta_path = args.output / "meta.json"
    if args.resume and meta_path.exists():
        prev_meta = json.loads(meta_path.read_text())
        if prev_meta.get("smoke") != meta["smoke"] or prev_meta.get("manifest_sha256") != meta["manifest_sha256"]:
            raise ValueError(
                f"Resume metadata mismatch in {meta_path}: smoke/manifest differs from existing output."
            )
    _atomic_write_json(meta_path, meta)

    failed = 0
    if "grad_conflict" in args.suites:
        res1 = run_suite_grad_conflict(
            data,
            args.output,
            device=device,
            offline=args.offline,
            smoke=args.smoke,
            resume=args.resume,
            eval_test=args.eval_test,
            seed_filter=seed_filter,
        )
        failed += sum(1 for r in res1.values() if r.get("status") == "failed")
    if "ccpr_low_p" in args.suites:
        res2 = run_suite_ccpr_low_p(
            data,
            args.output,
            device=device,
            offline=args.offline,
            smoke=args.smoke,
            resume=args.resume,
            eval_test=args.eval_test,
            seed_filter=seed_filter,
        )
        failed += sum(1 for r in res2.values() if r.get("status") == "failed")
    if "sg_views" in args.suites:
        res3 = run_suite_sg_views(
            data,
            args.output,
            device=device,
            offline=args.offline,
            smoke=args.smoke,
            resume=args.resume,
            eval_test=args.eval_test,
            seed_filter=seed_filter,
        )
        failed += sum(1 for r in res3.values() if r.get("status") == "failed")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

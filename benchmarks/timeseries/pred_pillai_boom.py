"""Track B 1D Time-Series Benchmark: Context-Normalized Within-Trajectory Predictive Pillai SNR.

Self-contained PyTorch 1D ViT-XS trainer + screened BOOM trajectory manifest builder +
offline CPU forecasting & transfer evaluator (`prepare`, `train`, `eval`):
  - Reuses the 288 training-split BOOM `.arrow` files (`p0-668c-pool1/cache/`) and P0 tasks
    (`p0-668c-tasks1/tasks/`) with explicit channel-SHA exclusion and shape-correlation screening
    (>= 0.9999 on both 512-sample contexts and 64-sample futures against eval & historical splits).
  - Samples M=4 strictly non-overlapping (512 ctx, 64 fut) blocks SPREAD randomly across each
    continuous trajectory (`fut_start[m] == ctx_end[m]`, `ctx_start[m+1] >= fut_end[m]`,
    <= 1 channel per query per batch), avoiding the M=4 consecutive AR(rho) attenuation trap.
  - Complete predictive graph: y_hat = g_phi(P_theta(f_theta(x_ctx))), y = P_tgt(f_tgt(x_fut)),
    where `f` is a 1D ViT-XS (dim=256, depth=8, heads=4, patch=8, sinusoidal PE handling both
    64-patch context and 8-patch future), `P` is hidden-LN + linear 256->64, `g` is a 2-layer
    64->64 MLP.
  - Compares 6 matched arms on the exact same eligible trajectory pool:
      1. `pred_pillai_live`         (Pred-Pillai-LW, iid LW, within-traj, live target — primary)
      2. `pred_between_live`        (Pred-Pillai-LW, iid LW, between-traj, live target — H11a ctrl)
      3. `pred_pillai_ema`          (Pred-Pillai-LW, iid LW, within-traj, detached EMA target)
      4. `pred_mse_ema`             (L2-normalized predictive MSE, detached EMA target)
      5. `multiview_mmse_lw`        (P0-matched V=3 masked 512-sample views + MMSE-LW)
      6. `random_init`              (step-0 untrained ViT-XS control)
      + optional `pred_pillai_live_cluster` (seed 81 trajectory-clustered LW sensitivity check)
  - Offline CPU `eval` uses query-clustered paired bootstrap (64 BOOM queries) for every BOOM
    metric (primary: mean log MAE ratio vs persistence; secondary: median per-window MAE,
    query-mean MAE, query-median MAE, leave-worst-query-out, horizon slices 1-8/9-32/33-64)
    across matched direct, augmented, residual-from-last (incl. exact zero-correction alpha=inf),
    and Huber/asinh robust readouts + transfer tasks (CauKer, sine_frequency_hz, rare, UCR).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import Tensor, nn

from benchmarks.common.runtime import compute_rankme_and_pr, seed_everything
from losses import MMSELWLoss, PredPillaiLWLoss

CTX_LEN = 512
FUT_LEN = 64
PAIR_LEN = CTX_LEN + FUT_LEN  # 576
N_WIN = 4
MIN_TRAJ_LEN = N_WIN * PAIR_LEN  # 2304
ASINH_SCALE = 5.0
RIDGE_ALPHA_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, float("inf"))
TRAJ_STEPS_DEFAULT = (250, 625, 1250, 2500, 3750, 5000)


# ---------------------------------------------------------------------------
# Self-contained 1D ViT-XS with Sinusoidal PE (handles 64-patch ctx & 8-patch fut)
# ---------------------------------------------------------------------------
def _sinusoidal_pe(n_pos: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    pos = torch.arange(n_pos, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1))
    ang = pos * freq.unsqueeze(0)
    pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe.to(dtype=dtype).unsqueeze(0)


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TimeSeriesViTXS(nn.Module):
    """Self-contained 1D Patch ViT-XS encoder (matching P0 dim=256, depth=8, patch=8)."""

    def __init__(
        self,
        *,
        dim: int = 256,
        depth: int = 8,
        num_heads: int = 4,
        patch_size: int = 8,
        proj_dim: int = 64,
        proj_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.patch_size = int(patch_size)
        self.proj_dim = int(proj_dim)
        self.proj_hidden = int(proj_hidden)

        self.patch_embed = nn.Linear(self.patch_size, self.dim)
        self.blocks = nn.ModuleList([_TransformerBlock(self.dim, self.num_heads) for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.dim)
        # Hidden-LN + raw linear projector (matching P0 LeJEPA recipe)
        self.proj = nn.Sequential(
            nn.Linear(self.dim, self.proj_hidden, bias=False),
            nn.LayerNorm(self.proj_hidden),
            nn.GELU(),
            nn.Linear(self.proj_hidden, self.proj_dim, bias=True),
        )
        # Predictor g_phi: P_theta(f_theta(x_ctx)) -> R^{proj_dim}
        self.predictor = nn.Sequential(
            nn.Linear(self.proj_dim, self.proj_hidden, bias=False),
            nn.LayerNorm(self.proj_hidden),
            nn.GELU(),
            nn.Linear(self.proj_hidden, self.proj_dim, bias=True),
        )

    def encode_tokens(self, x: Tensor, patch_indices: Tensor | None = None) -> Tensor:
        """Encode 1D tensor ``(B, L)`` (or subset of patch indices ``(B, K)``) into final post-LN tokens."""
        bsz, length = x.shape
        n_patches = length // self.patch_size
        patches = x[:, : n_patches * self.patch_size].reshape(bsz, n_patches, self.patch_size).float()
        tok = self.patch_embed(patches).float()
        pe = _sinusoidal_pe(n_patches, self.dim, x.device, torch.float32)
        tok = tok + pe
        if patch_indices is not None:
            idx = patch_indices.unsqueeze(-1).expand(-1, -1, self.dim)
            tok = torch.gather(tok, dim=1, index=idx)
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok)

    def forward_features(self, x: Tensor, patch_indices: Tensor | None = None) -> dict[str, Tensor]:
        tok = self.encode_tokens(x, patch_indices=patch_indices)
        mean_h = tok.mean(dim=1).float()
        # Disable autocast around projector & predictor so fp64 loss never sees bf16-rounded inputs
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z = self.proj(mean_h)
            pred_z = self.predictor(z)
        return {
            "L8": mean_h,
            "last": tok[:, -1].float(),
            "recent": tok[:, -min(8, tok.shape[1]) :].mean(dim=1).float(),
            "event": (tok - tok.mean(dim=1, keepdim=True)).abs().amax(dim=1).float(),
            "proj": z,
            "pred_head": pred_z,
        }


def _save_ts_safetensors(model: TimeSeriesViTXS, out_dir: Path, metadata: dict[str, Any]) -> str:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    w_path = out_dir / "model.safetensors"
    w_tmp = out_dir / "model.safetensors.tmp"
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(w_tmp))
    os.replace(w_tmp, w_path)
    sha256 = hashlib.sha256(w_path.read_bytes()).hexdigest()
    cfg = {
        "dim": model.dim,
        "depth": model.depth,
        "num_heads": model.num_heads,
        "patch_size": model.patch_size,
        "proj_dim": model.proj_dim,
        "proj_hidden": model.proj_hidden,
        "checkpoint_sha256": sha256,
        "metadata": metadata,
    }
    c_tmp = out_dir / "config.json.tmp"
    c_tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    os.replace(c_tmp, out_dir / "config.json")
    return sha256


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Screened BOOM Trajectory Pool & Spread Non-Overlapping Sampler
# ---------------------------------------------------------------------------
def _zscore_rows(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    mu = x64.mean(axis=1, keepdims=True)
    sd = np.maximum(x64.std(axis=1, keepdims=True), 1e-12)
    return ((x64 - mu) / sd).astype(np.float32)


def _max_abs_corr(cand_z: np.ndarray, ref_z: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Return max absolute correlation of each z-scored candidate row against z-scored reference bank."""
    if len(cand_z) == 0 or len(ref_z) == 0:
        return np.zeros(len(cand_z), dtype=np.float32)
    d = float(cand_z.shape[1])
    out = np.empty(len(cand_z), dtype=np.float32)
    for i in range(0, len(cand_z), chunk):
        c = cand_z[i : i + chunk]
        mx = np.zeros(len(c), dtype=np.float32)
        for j in range(0, len(ref_z), 2048):
            r = ref_z[j : j + 2048]
            corr = np.abs(c @ r.T) / d
            mx = np.maximum(mx, corr.max(axis=1))
        out[i : i + chunk] = mx
    return out


def _valid_context_mask(ctx: np.ndarray) -> np.ndarray:
    c64 = np.asarray(ctx, dtype=np.float64)
    finite = np.isfinite(c64).all(axis=1)
    sd = c64.std(axis=1)
    mx = np.abs(c64).max(axis=1)
    return finite & (sd > np.maximum(1e-10, 1e-8 * mx))


def prepare_screened_boom_manifest(
    boom_cache_dir: Path,
    tasks_dir: Path,
    out_dir: Path,
    *,
    smoke: bool = False,
) -> Path:
    """Build & freeze a channel- and shape-screened BOOM training trajectory manifest.

    Every retained trajectory is truncated BEFORE screening, checked against the P0 training
    query allowlist and eval channel SHA-256 hashes, and every candidate start on a stride-64
    grid is verified finite, non-flat, and strictly < 0.9999 abs-correlation against eval and
    historical contexts/futures. Both predictive and multi-view trainers sample exclusively
    from these verified clean starts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "boom_traj_manifest.json"
    npz_path = out_dir / "boom_trajectories.npz"
    if manifest_path.exists() and npz_path.exists():
        existing = json.loads(manifest_path.read_text())
        if bool(existing.get("smoke", False)) != bool(smoke):
            raise RuntimeError(
                f"Manifest smoke mismatch in {manifest_path}: existing smoke={existing.get('smoke')} vs requested {smoke}"
            )
        return manifest_path

    if smoke:
        rng = np.random.default_rng(74)
        n_q = 16
        trajs: dict[str, np.ndarray] = {}
        entries = []
        for q in range(n_q):
            t_len = MIN_TRAJ_LEN + 512
            s = np.zeros(t_len, dtype=np.float64)
            freq = 0.01 + 0.04 * (q / n_q)
            for t in range(1, t_len):
                s[t] = 0.92 * s[t - 1] + 0.35 * rng.standard_normal() + 0.5 * math.sin(2.0 * math.pi * freq * t)
            valid_starts = list(range(0, t_len - PAIR_LEN + 1, 64))
            key = f"t{q:04d}"
            trajs[key] = s
            entries.append(
                {
                    "key": key,
                    "query": f"smoke-q{q:02d}",
                    "length": int(t_len),
                    "valid_starts": valid_starts,
                    "sha256": hashlib.sha256(s.tobytes()).hexdigest(),
                }
            )
        npz_tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
        np.savez_compressed(npz_tmp, **trajs)
        os.replace(npz_tmp, npz_path)
        manifest = {
            "schema": "boom-traj-v2",
            "smoke": True,
            "min_traj_len": MIN_TRAJ_LEN,
            "n_trajectories": len(entries),
            "n_queries": n_q,
            "excluded_channel_sha": 0,
            "excluded_shape_corr": 0,
            "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            "entries": entries,
        }
        _atomic_write_json(manifest_path, manifest)
        return manifest_path

    import pyarrow as pa

    # 1. Fail-closed P0 training query allowlist & eval channel SHA-256 exclusion
    train_json_path = boom_cache_dir.parent / "train" / "train.json"
    if not train_json_path.exists():
        raise FileNotFoundError(f"Required P0 training allowlist missing: {train_json_path}")
    train_meta = json.loads(train_json_path.read_text())
    train_allowlist = sorted(train_meta.get("arrows", {}).keys())
    if len(train_allowlist) < 64:
        raise RuntimeError(f"Unexpected P0 train.json arrow count: {len(train_allowlist)}")

    eval_chan_hashes: set[str] = set()
    eval_queries: set[str] = set()
    for split in ("fit", "dev", "test"):
        jp = tasks_dir / f"boom.{split}.json"
        if not jp.exists():
            raise FileNotFoundError(f"Required BOOM eval metadata missing: {jp}")
        for row in json.loads(jp.read_text()):
            h_val = str(row[4])
            if len(h_val) != 64:
                raise ValueError(f"Expected 64-char hex sha256 in {jp}, got {h_val!r}")
            eval_chan_hashes.add(h_val)
            eval_queries.add(str(row[0]))
    if not eval_chan_hashes:
        raise RuntimeError("Empty eval channel hash set")
    overlap_q = set(train_allowlist) & eval_queries
    if overlap_q:
        raise RuntimeError(f"Train/eval query overlap detected: {sorted(overlap_q)[:5]}")

    # 2. Fail-closed reference banks: ALL boom.{fit,dev,test} + history.{fit,test}
    ref_ctx_512_list: list[np.ndarray] = []
    ref_fut_64_list: list[np.ndarray] = []
    for fname in ("boom.fit.npz", "boom.dev.npz", "boom.test.npz", "history.fit.npz", "history.test.npz"):
        fp = tasks_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Required screening reference file missing: {fp}")
        with np.load(fp) as f:
            x = f["x"]
            ok = _valid_context_mask(x)
            if ok.any():
                ref_ctx_512_list.append(_zscore_rows(x[ok]))
            if "y" in f and f["y"].ndim == 2 and f["y"].shape[1] == FUT_LEN:
                yf = f["y"]
                ok_y = _valid_context_mask(yf)
                if ok_y.any():
                    ref_fut_64_list.append(_zscore_rows(yf[ok_y]))
    ref_ctx_512 = np.concatenate(ref_ctx_512_list, axis=0)
    ref_fut_64 = np.concatenate(ref_fut_64_list, axis=0)

    # 3. Iterate strictly over allowlisted training .arrow files; truncate BEFORE full-grid screening
    rng = np.random.default_rng(20261225)
    seen_series: set[str] = set()
    excluded_chan = 0
    excluded_short = 0
    excluded_flat = 0
    excluded_corr = 0
    trajs_dict: dict[str, np.ndarray] = {}
    entries_list: list[dict[str, Any]] = []
    queries_seen: set[str] = set()

    for query_id in train_allowlist:
        af = boom_cache_dir / f"{query_id}.arrow"
        if not af.exists():
            raise FileNotFoundError(f"Allowlisted training arrow missing: {af}")
        table = pa.ipc.open_stream(str(af)).read_all()
        kept_for_query = 0
        for j, item in enumerate(table["target"]):
            if not item.is_valid:
                continue
            channels = item.values if pa.types.is_nested(item.values.type) else [item]
            perm = rng.permutation(len(channels))[:32]
            for c_idx in perm:
                ch = channels[int(c_idx)]
                if not ch.is_valid:
                    continue
                arr_full = ch.values.to_numpy(zero_copy_only=False).astype(np.float64)
                if len(arr_full) < MIN_TRAJ_LEN or not np.isfinite(arr_full).all():
                    excluded_short += 1
                    continue
                # Full-channel SHA-256 matches P0 pools.py float64 convention
                h = hashlib.sha256(arr_full.tobytes()).hexdigest()
                if h in eval_chan_hashes:
                    excluded_chan += 1
                    continue
                if h in seen_series:
                    continue
                # Truncate BEFORE screening every candidate stride-64 start on the retained slice
                arr = arr_full[:16384].copy()
                cand_starts = np.arange(0, len(arr) - PAIR_LEN + 1, 64, dtype=np.int64)
                ctxs = np.stack([arr[s : s + CTX_LEN] for s in cand_starts], axis=0)
                futs = np.stack([arr[s + CTX_LEN : s + PAIR_LEN] for s in cand_starts], axis=0)
                valid_mask = _valid_context_mask(ctxs)
                if int(valid_mask.sum()) < N_WIN:
                    excluded_flat += 1
                    continue
                cand_starts = cand_starts[valid_mask]
                ctxs = ctxs[valid_mask]
                futs = futs[valid_mask]
                c_corr = _max_abs_corr(_zscore_rows(ctxs), ref_ctx_512)
                clean_mask = c_corr < 0.9999
                ok_f = _valid_context_mask(futs)
                if ok_f.any() and len(ref_fut_64) > 0:
                    f_corr = np.zeros(len(futs), dtype=np.float32)
                    f_corr[ok_f] = _max_abs_corr(_zscore_rows(futs[ok_f]), ref_fut_64)
                    clean_mask &= f_corr < 0.9999
                clean_starts = cand_starts[clean_mask]
                # Verify >= N_WIN mutually non-overlapping clean starts exist (greedy check)
                chosen_nonov: list[int] = []
                for s_val in clean_starts.tolist():
                    if not chosen_nonov or s_val >= chosen_nonov[-1] + PAIR_LEN:
                        chosen_nonov.append(s_val)
                if len(chosen_nonov) < N_WIN:
                    excluded_corr += 1
                    continue
                seen_series.add(h)
                key = f"t{len(entries_list):05d}"
                # Store float64 to preserve precision on large-offset channels
                trajs_dict[key] = arr.astype(np.float64)
                entries_list.append(
                    {
                        "key": key,
                        "query": query_id,
                        "row_idx": int(j),
                        "chan_idx": int(c_idx),
                        "length": int(len(arr)),
                        "valid_starts": [int(s_val) for s_val in clean_starts.tolist()],
                        "sha256": h,
                    }
                )
                queries_seen.add(query_id)
                kept_for_query += 1
                if kept_for_query >= 16:
                    break
            if kept_for_query >= 16:
                break

    if len(queries_seen) < 64:
        raise RuntimeError(f"Expected >= 64 eligible independent queries after screening, got {len(queries_seen)}")

    npz_tmp = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(npz_tmp, **trajs_dict)
    os.replace(npz_tmp, npz_path)
    manifest = {
        "schema": "boom-traj-v2",
        "smoke": False,
        "min_traj_len": MIN_TRAJ_LEN,
        "n_allowlist_queries": len(train_allowlist),
        "n_trajectories": len(entries_list),
        "n_queries": len(queries_seen),
        "excluded_channel_sha": excluded_chan,
        "excluded_short_or_nonfinite": excluded_short,
        "excluded_flat": excluded_flat,
        "excluded_shape_corr": excluded_corr,
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "entries": entries_list,
    }
    _atomic_write_json(manifest_path, manifest)
    print(
        f"[boom-prep] Screened {len(entries_list)} trajectories across {len(queries_seen)} queries "
        f"(excluded: chan={excluded_chan}, corr={excluded_corr}, flat={excluded_flat})",
        flush=True,
    )
    return manifest_path


class ScreenedTrajectorySampler:
    """Samples N_T distinct queries (<=1 channel/query/batch) x M=4 spread verified clean blocks."""

    def __init__(self, manifest_path: Path, seed: int) -> None:
        self.manifest = json.loads(manifest_path.read_text())
        self.smoke = bool(self.manifest.get("smoke", False))
        npz_path = manifest_path.with_name("boom_trajectories.npz")
        data = np.load(npz_path)
        self.by_query: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for e in self.manifest["entries"]:
            arr = data[e["key"]].astype(np.float64)
            starts = np.asarray(e["valid_starts"], dtype=np.int64)
            self.by_query.setdefault(e["query"], []).append((arr, starts))
        self.queries = sorted(self.by_query.keys())
        self.rng = np.random.default_rng(seed)

    def _sample_spread_clean_starts(self, valid_starts: np.ndarray, n_win: int = N_WIN) -> np.ndarray:
        """Pick ``n_win`` mutually non-overlapping starts from verified clean starts, spread randomly."""
        # Divide valid_starts into n_win ordered strata and pick randomly with strict >= PAIR_LEN separation
        for _ in range(32):
            cand = np.sort(self.rng.choice(valid_starts, size=min(len(valid_starts), n_win * 3), replace=False))
            picked = [int(cand[0])]
            for s in cand[1:]:
                if int(s) >= picked[-1] + PAIR_LEN:
                    picked.append(int(s))
                    if len(picked) == n_win:
                        return np.asarray(picked, dtype=np.int64)
        # Deterministic greedy fallback over all verified clean starts (guaranteed >= n_win by manifest)
        picked = [int(valid_starts[0])]
        for s in valid_starts[1:]:
            if int(s) >= picked[-1] + PAIR_LEN:
                picked.append(int(s))
                if len(picked) == n_win:
                    return np.asarray(picked, dtype=np.int64)
        raise RuntimeError(f"Insufficient non-overlapping verified starts ({len(picked)} < {n_win})")

    def sample_predictive_batch(
        self, n_traj: int, *, n_win: int = N_WIN
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(ctx_norm, fut_norm, ctx_raw, fut_raw)`` of shapes ``(M, N_T, 512/64)``."""
        if (not self.smoke) and n_traj > len(self.queries):
            raise RuntimeError(f"Requested n_traj={n_traj} distinct queries > available {len(self.queries)}")
        chosen_q = self.rng.choice(len(self.queries), size=n_traj, replace=(n_traj > len(self.queries)))
        ctx_raw = np.empty((n_win, n_traj, CTX_LEN), dtype=np.float64)
        fut_raw = np.empty((n_win, n_traj, FUT_LEN), dtype=np.float64)
        ctx_norm = np.empty((n_win, n_traj, CTX_LEN), dtype=np.float32)
        fut_norm = np.empty((n_win, n_traj, FUT_LEN), dtype=np.float32)

        for i, q_idx in enumerate(chosen_q):
            q_list = self.by_query[self.queries[int(q_idx)]]
            arr, valid_starts = q_list[int(self.rng.integers(0, len(q_list)))]
            starts = self._sample_spread_clean_starts(valid_starts, n_win=n_win)
            ctxs = np.stack([arr[s : s + CTX_LEN] for s in starts], axis=0)
            futs = np.stack([arr[s + CTX_LEN : s + PAIR_LEN] for s in starts], axis=0)
            if not _valid_context_mask(ctxs).all():
                raise RuntimeError("Verified clean start unexpectedly failed context validity check")
            mu = ctxs.mean(axis=1, keepdims=True)
            sd = np.maximum(ctxs.std(axis=1, keepdims=True), 1e-12)
            ctx_raw[:, i, :] = ctxs
            fut_raw[:, i, :] = futs
            ctx_norm[:, i, :] = ((ctxs - mu) / sd).astype(np.float32)
            fut_scaled = (futs - mu) / sd
            fut_norm[:, i, :] = (ASINH_SCALE * np.arcsinh(fut_scaled / ASINH_SCALE)).astype(np.float32)
        return ctx_norm, fut_norm, ctx_raw, fut_raw

    def sample_multiview_windows(self, batch_size: int) -> np.ndarray:
        """Sample ``batch_size`` z-scored 512-sample windows strictly from verified clean starts."""
        out = np.zeros((batch_size, CTX_LEN), dtype=np.float32)
        for i in range(batch_size):
            q_list = self.by_query[self.queries[int(self.rng.integers(0, len(self.queries)))]]
            arr, valid_starts = q_list[int(self.rng.integers(0, len(q_list)))]
            s = int(valid_starts[int(self.rng.integers(0, len(valid_starts)))])
            w = arr[s : s + CTX_LEN]
            sd = max(float(w.std()), 1e-12)
            out[i] = ((w - w.mean()) / sd).astype(np.float32)
        return out


def _sample_p0_patch_masks(rng: np.random.Generator, bsz: int) -> Tensor:
    """Exact P0 LeJEPA 2-patch block masks: 2 local views of 10-19 2-patch blocks each."""
    k = int(rng.integers(10, 20))
    blocks = rng.random((2, bsz, 32)).argsort(axis=2)[:, :, :k]
    blocks.sort(axis=2)
    idx = (2 * blocks[..., None] + np.arange(2)).reshape(2, bsz, 2 * k)
    return torch.from_numpy(idx.astype(np.int64))


def _update_ema(ema_mod: nn.Module, online_mod: nn.Module, momentum: float) -> None:
    with torch.no_grad():
        for p_ema, p_on in zip(ema_mod.parameters(), online_mod.parameters(), strict=True):
            p_ema.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)


def track_b_jobs(*, smoke: bool = False) -> list[dict[str, Any]]:
    steps = 10 if smoke else 5000
    n_traj = 8 if smoke else 64
    seeds = (81,) if smoke else (81, 82)
    traj_steps = [5, 10] if smoke else list(TRAJ_STEPS_DEFAULT)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        arms = [
            ("random_init", 0, {}),
            ("pred_pillai_live", steps, {"shrink_mode": "iid", "detach_target": False, "target_cov_mode": "within"}),
            ("pred_between_live", steps, {"shrink_mode": "iid", "detach_target": False, "target_cov_mode": "between"}),
            ("pred_pillai_ema", steps, {"shrink_mode": "iid", "detach_target": True, "target_cov_mode": "within"}),
            ("pred_mse_ema", steps, {}),
            ("multiview_mmse_lw", steps, {}),
        ]
        if seed == 81:
            arms.append(
                ("pred_pillai_live_cluster", steps, {"shrink_mode": "cluster", "detach_target": False, "target_cov_mode": "within"})
            )
        for arm, st, lkw in arms:
            jobs.append(
                {
                    "id": f"s{seed}-ts-{arm}",
                    "arm": arm,
                    "seed": seed,
                    "steps": st,
                    "n_traj": n_traj,
                    "n_win": N_WIN,
                    "lr": 3e-4,
                    "weight_decay": 5e-2,
                    "warmup_steps": 2 if smoke else 250,
                    "loss_kwargs": lkw,
                    "traj_steps": [] if st == 0 else traj_steps,
                }
            )
    return jobs


@torch.no_grad()
def _compute_shortcut_and_null_diagnostics(
    model: TimeSeriesViTXS,
    ema_model: TimeSeriesViTXS | None,
    sampler: ScreenedTrajectorySampler,
    *,
    device: torch.device,
    n_traj: int,
) -> dict[str, float]:
    """Compute RankMe, within/between target var, before/after-norm permutation nulls, and persistence R^2."""
    model.eval()
    target_net = ema_model if ema_model is not None else model
    target_net.eval()

    ctx_n, fut_n, ctx_raw, fut_raw = sampler.sample_predictive_batch(n_traj=n_traj)
    ctx_t = torch.from_numpy(ctx_n).to(device)
    fut_t = torch.from_numpy(fut_n).to(device)
    m_n, b_n = ctx_t.shape[:2]

    f_ctx = model.forward_features(ctx_t.reshape(m_n * b_n, CTX_LEN))
    h_ctx = f_ctx["L8"]
    y_hat = f_ctx["pred_head"].reshape(m_n, b_n, -1)
    y_fut = target_net.forward_features(fut_t.reshape(m_n * b_n, FUT_LEN))["proj"].reshape(m_n, b_n, -1)

    # 1. Real loss vs AFTER-normalization permutation vs BEFORE-normalization raw-future replacement
    crit_diag = PredPillaiLWLoss(shrink=True, shrink_mode="iid", detach_target=True)
    loss_real, mets_real = crit_diag(y_hat, y_fut, return_metrics=True)
    perm = torch.roll(torch.arange(b_n, device=device), shifts=1)
    loss_perm_after = crit_diag(y_hat, y_fut[:, perm, :]).item()

    # Replace raw future with another trajectory's raw future BEFORE context normalization
    fut_raw_swapped = np.roll(fut_raw, shift=1, axis=1)
    mu_c = ctx_raw.mean(axis=2, keepdims=True)
    sd_c = np.maximum(ctx_raw.std(axis=2, keepdims=True), 1e-6)
    fut_before_norm = (ASINH_SCALE * np.arcsinh(((fut_raw_swapped - mu_c) / sd_c) / ASINH_SCALE)).astype(np.float32)
    y_fut_before = target_net.forward_features(
        torch.from_numpy(fut_before_norm).to(device).reshape(m_n * b_n, FUT_LEN)
    )["proj"].reshape(m_n, b_n, -1)
    loss_perm_before = crit_diag(y_hat, y_fut_before).item()

    # 2. Separate RankMe/PR_c + within vs between target variance
    h_np = h_ctx.float().cpu().numpy()
    y_np = y_fut.reshape(m_n * b_n, -1).float().cpu().numpy()
    p_np = y_hat.reshape(m_n * b_n, -1).float().cpu().numpy()
    gh = compute_rankme_and_pr(h_np)
    gy = compute_rankme_and_pr(y_np)
    gp = compute_rankme_and_pr(p_np)

    y_3d = y_fut.float().cpu().numpy()
    y_bar = y_3d.mean(axis=0, keepdims=True)
    var_within = float(np.mean(np.sum((y_3d - y_bar) ** 2, axis=-1)) * (m_n / max(m_n - 1, 1)))
    var_between = float(np.mean(np.sum((y_bar[0] - y_bar[0].mean(axis=0, keepdims=True)) ** 2, axis=-1)))

    # 3. Context-only persistence-lift shortcut audit: split STRICTLY BY TRAJECTORY (not window!)
    half_t = b_n // 2
    ctx_last_norm = ctx_n[:, :, -1:]
    ctx_mu_log = np.arcsinh(ctx_raw.mean(axis=2, keepdims=True))
    ctx_sd_log = np.log1p(np.maximum(ctx_raw.std(axis=2, keepdims=True), 0.0))
    x_ctx_3d = np.concatenate([ctx_last_norm, ctx_mu_log, ctx_sd_log], axis=-1)  # (M, N_T, 3)
    x_fut_3d = np.concatenate(
        [fut_n.mean(axis=2, keepdims=True), fut_n.std(axis=2, keepdims=True)], axis=-1
    )

    def _poly_r2_by_traj(x_3d: np.ndarray, y_3d_in: np.ndarray) -> float:
        if half_t < 2:
            return float("nan")
        x_tr_raw = x_3d[:, :half_t, :].reshape(-1, x_3d.shape[-1])
        x_va_raw = x_3d[:, half_t:, :].reshape(-1, x_3d.shape[-1])
        y_tr = y_3d_in[:, :half_t, :].reshape(-1, y_3d_in.shape[-1])
        y_va = y_3d_in[:, half_t:, :].reshape(-1, y_3d_in.shape[-1])
        poly = PolynomialFeatures(degree=3, include_bias=False)
        sc = StandardScaler()
        x_tr = sc.fit_transform(poly.fit_transform(x_tr_raw))
        x_va = sc.transform(poly.transform(x_va_raw))
        reg = Ridge(alpha=10.0).fit(x_tr, y_tr)
        pred = reg.predict(x_va)
        ss_res = float(np.sum((y_va - pred) ** 2))
        ss_tot = float(np.sum((y_va - y_va.mean(axis=0, keepdims=True)) ** 2))
        return float(1.0 - ss_res / max(ss_tot, 1e-12))

    # Out-of-sample persistence-only linear predictor from context scalars (fit on :half_t, eval on half_t:)
    if half_t >= 2:
        sc_p = StandardScaler().fit(x_ctx_3d[:, :half_t, :].reshape(-1, 3))
        reg_p = Ridge(alpha=10.0).fit(
            sc_p.transform(x_ctx_3d[:, :half_t, :].reshape(-1, 3)),
            y_3d[:, :half_t, :].reshape(-1, y_3d.shape[-1]),
        )
        y_hat_persist_val = reg_p.predict(
            sc_p.transform(x_ctx_3d[:, half_t:, :].reshape(-1, 3))
        ).reshape(m_n, b_n - half_t, -1)
        loss_persist_only = crit_diag(
            torch.from_numpy(y_hat_persist_val).to(device), y_fut[:, half_t:, :]
        ).item()
    else:
        loss_persist_only = float("nan")

    return {
        "diag_loss_real": float(loss_real.item()),
        "diag_loss_perm_before_norm": float(loss_perm_before),
        "diag_loss_perm_after_norm": float(loss_perm_after),
        "diag_loss_persist_only_pred": float(loss_persist_only),
        "diag_alpha_lw_iid": float(mets_real["alpha_lw_iid"].item()),
        "diag_alpha_lw_cluster": float(mets_real["alpha_lw_cluster"].item()),
        "h_ctx_rankme": float(gh["rankme"]),
        "h_ctx_pr_c": float(gh["pr_c"]),
        "y_fut_rankme": float(gy["rankme"]),
        "y_fut_pr_c": float(gy["pr_c"]),
        "y_hat_rankme": float(gp["rankme"]),
        "y_hat_pr_c": float(gp["pr_c"]),
        "var_within_traj": var_within,
        "var_between_traj": var_between,
        "ctx_only_poly3_r2_on_y": _poly_r2_by_traj(x_ctx_3d, y_3d),
        "fut_summary_poly3_r2_on_y": _poly_r2_by_traj(x_fut_3d, y_3d),
    }


@torch.no_grad()
def _extract_task_features(
    model: TimeSeriesViTXS,
    tasks_dir: Path,
    out_npz: Path,
    *,
    device: torch.device,
    smoke: bool,
) -> None:
    """Extract canonical FP32 features for BOOM, CauKer, sine_frequency_hz, rare, and UCR tasks."""
    model.eval()
    arrays_out: dict[str, np.ndarray] = {}
    if smoke:
        rng = np.random.default_rng(77)
        for split, n in (("fit", 48), ("dev", 32), ("test", 48)):
            x = rng.standard_normal((n, CTX_LEN)).astype(np.float64)
            x_z = _zscore_rows(x)
            feats = model.forward_features(torch.from_numpy(x_z).to(device))
            for k, v in feats.items():
                arrays_out[f"boom.{split}__{k}"] = v.float().cpu().numpy()
        tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
        np.savez_compressed(tmp_npz, **arrays_out)
        os.replace(tmp_npz, out_npz)
        return

    task_files = [
        "boom.fit", "boom.dev", "boom.test",
        "cauker.fit", "cauker.dev", "cauker.test",
        "sine_frequency_hz.fit", "sine_frequency_hz.dev", "sine_frequency_hz.test",
        "rare.fit", "rare.dev", "rare.test",
    ]
    for p in sorted(tasks_dir.glob("ucr_*.fit.npz")):
        stem = p.name.replace(".fit.npz", "")
        task_files.extend([f"{stem}.fit", f"{stem}.dev", f"{stem}.test"])

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for key in task_files:
            fp = tasks_dir / f"{key}.npz"
            if not fp.exists():
                continue
            with np.load(fp) as f:
                x = _zscore_rows(f["x"])
            chunks: dict[str, list[np.ndarray]] = {}
            for i in range(0, len(x), 256):
                xb = torch.from_numpy(x[i : i + 256]).to(device)
                feats = model.forward_features(xb)
                for fn, fv in feats.items():
                    chunks.setdefault(fn, []).append(fv.float().cpu().numpy())
            for fn, parts in chunks.items():
                arrays_out[f"{key}__{fn}"] = np.concatenate(parts, axis=0).astype(np.float32)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **arrays_out)
    os.replace(tmp_npz, out_npz)


def run_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_enabled = bool(device.type == "cuda")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = Path(args.tasks_dir)
    manifest_path = prepare_screened_boom_manifest(Path(args.boom_cache_dir), tasks_dir, out_dir, smoke=args.smoke)

    dim = 64 if args.smoke else 256
    depth = 2 if args.smoke else 8
    heads = 2 if args.smoke else 4

    jobs = track_b_jobs(smoke=args.smoke)
    if args.only_ids:
        keep = {x.strip() for x in args.only_ids.split(",") if x.strip()}
        unknown = keep - {j["id"] for j in jobs}
        if unknown:
            raise ValueError(f"Unknown --only-ids: {sorted(unknown)}")
        jobs = [j for j in jobs if j["id"] in keep]

    feat_dir = out_dir / "features"
    meta_dir = out_dir / "train_meta"
    ckpt_root = out_dir / "checkpoints"
    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for job in jobs:
        jid = job["id"]
        fp = {"schema": "ts-track-b-v2", "smoke": bool(args.smoke), "job": job, "manifest_sha256": manifest_sha}
        feat_file = feat_dir / f"{jid}.npz"
        meta_file = meta_dir / f"{jid}.json"
        if feat_file.exists() and meta_file.exists():
            prior_m = json.loads(meta_file.read_text())
            if prior_m.get("_fp") != fp:
                raise RuntimeError(f"Fingerprint mismatch for existing {jid} in {meta_file}")
            print(f"[ts] skip verified completed {jid}", flush=True)
            continue

        seed = int(job["seed"])
        seed_everything(seed)
        model = TimeSeriesViTXS(dim=dim, depth=depth, num_heads=heads, patch_size=8, proj_dim=64, proj_hidden=dim).to(device)
        arm = str(job["arm"])
        use_ema = arm in ("pred_pillai_ema", "pred_mse_ema")
        ema_model = copy.deepcopy(model).to(device) if use_ema else None
        if ema_model is not None:
            for p in ema_model.parameters():
                p.requires_grad_(False)

        if arm in ("pred_pillai_live", "pred_between_live", "pred_pillai_ema", "pred_pillai_live_cluster"):
            criterion: nn.Module | None = PredPillaiLWLoss(**job["loss_kwargs"]).to(device)
        elif arm == "multiview_mmse_lw":
            criterion = MMSELWLoss(shrink=True).to(device)
        else:
            criterion = None

        steps = int(job["steps"])
        n_traj = int(job["n_traj"])
        traj_set = {int(s) for s in job["traj_steps"]}
        inter_ckpts: list[dict[str, Any]] = []
        diag_hist: list[dict[str, Any]] = []
        step_logs: list[dict[str, Any]] = []

        s0_dir = ckpt_root / jid / "step0000"
        s0_sha = _save_ts_safetensors(model, s0_dir, {"step": 0, **job})
        inter_ckpts.append({"step": 0, "path": str(s0_dir.relative_to(out_dir)), "checkpoint_sha256": s0_sha})

        sampler = ScreenedTrajectorySampler(manifest_path, seed=seed + 30000)
        mask_rng = np.random.default_rng(seed + 40000)
        wall_sec = 0.0
        resume_path = out_dir / f"resume_{jid}.pt"

        if steps > 0:
            # Verify parameter routing: for multiview_mmse_lw predictor is unused; keep clean optimizer
            if arm == "multiview_mmse_lw":
                opt_params = [p for n, p in model.named_parameters() if not n.startswith("predictor.")]
            else:
                opt_params = list(model.parameters())
            optimizer = torch.optim.AdamW(opt_params, lr=float(job["lr"]), weight_decay=float(job["weight_decay"]))
            warmup = int(job["warmup_steps"])
            start_step = 0

            if resume_path.exists():
                st = torch.load(resume_path, map_location="cpu", weights_only=False)
                if st.get("_fp") != fp:
                    raise RuntimeError(f"Stale resume checkpoint {resume_path} with mismatched fingerprint")
                model.load_state_dict(st["model"])
                if ema_model is not None and st.get("ema_model") is not None:
                    ema_model.load_state_dict(st["ema_model"])
                optimizer.load_state_dict(st["optimizer"])
                start_step = int(st["step"])
                wall_sec = float(st["wall_sec"])
                step_logs = list(st["step_logs"])
                diag_hist = list(st["diag_hist"])
                inter_ckpts = list(st["inter_ckpts"])
                sampler.rng.bit_generator.state = st["sampler_rng"]
                mask_rng.bit_generator.state = st["mask_rng"]
                random.setstate(st["py_rng"])
                np.random.set_state(st["np_rng"])
                torch.set_rng_state(st["torch_rng"])
                if device.type == "cuda" and st.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(st["cuda_rng"])
                print(f"[ts] Resumed {jid} from step {start_step}", flush=True)

            t0 = time.monotonic()
            for step in range(start_step + 1, steps + 1):
                model.train()
                if step <= warmup:
                    lr_now = float(job["lr"]) * float(step) / float(max(warmup, 1))
                else:
                    prog = (step - warmup) / float(max(steps - warmup, 1))
                    lr_now = 1e-6 + 0.5 * (float(job["lr"]) - 1e-6) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                mets_step: dict[str, float] = {}
                if arm == "multiview_mmse_lw":
                    bsz_mv = n_traj * N_WIN
                    x_mv = torch.from_numpy(sampler.sample_multiview_windows(bsz_mv)).to(device)
                    masks = _sample_p0_patch_masks(mask_rng, bsz_mv).to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        z0 = model.forward_features(x_mv)["proj"]
                        z1 = model.forward_features(x_mv, patch_indices=masks[0])["proj"]
                        z2 = model.forward_features(x_mv, patch_indices=masks[1])["proj"]
                        views = torch.stack([z0, z1, z2], dim=0)
                        assert criterion is not None
                        loss, mets = criterion(views, return_metrics=True)
                    mets_step = {k: float(v.item()) for k, v in mets.items()}
                else:
                    ctx_n, fut_n, _, _ = sampler.sample_predictive_batch(n_traj=n_traj)
                    ctx_t = torch.from_numpy(ctx_n).to(device)
                    fut_t = torch.from_numpy(fut_n).to(device)
                    m_n, b_n = ctx_t.shape[:2]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        y_hat = model.forward_features(ctx_t.reshape(m_n * b_n, CTX_LEN))["pred_head"].reshape(m_n, b_n, -1)
                        if ema_model is not None:
                            with torch.no_grad():
                                y_fut = ema_model.forward_features(fut_t.reshape(m_n * b_n, FUT_LEN))["proj"].reshape(m_n, b_n, -1)
                        else:
                            y_fut = model.forward_features(fut_t.reshape(m_n * b_n, FUT_LEN))["proj"].reshape(m_n, b_n, -1)

                        if arm == "pred_mse_ema":
                            # L2-normalized target & prediction MSE (prevents trivial scale collapse)
                            p_u = F.normalize(y_hat.float(), p=2, dim=-1, eps=1e-8)
                            y_u = F.normalize(y_fut.detach().float(), p=2, dim=-1, eps=1e-8)
                            loss = (p_u - y_u).square().mean()
                            mets_step = {"mse_unit": float(loss.detach().item())}
                        else:
                            assert criterion is not None
                            loss, mets = criterion(y_hat, y_fut, return_metrics=True)
                            mets_step = {k: float(v.item()) for k, v in mets.items()}

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {jid} at step={step}")
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(opt_params, 1.0).item())
                optimizer.step()

                if ema_model is not None:
                    prog_m = step / float(max(steps, 1))
                    mom = 1.0 - (1.0 - 0.996) * 0.5 * (1.0 + math.cos(math.pi * prog_m))
                    _update_ema(ema_model, model, mom)

                if step % 50 == 0 or step in traj_set or step == steps:
                    step_logs.append({"step": step, "loss": float(loss.detach().item()), "grad_norm": grad_norm, **mets_step})

                if step in traj_set or step == steps:
                    diag = _compute_shortcut_and_null_diagnostics(model, ema_model, sampler, device=device, n_traj=n_traj)
                    diag["step"] = step
                    diag_hist.append(diag)
                    cdir = ckpt_root / jid / f"step{step:04d}"
                    csha = _save_ts_safetensors(model, cdir, {"step": step, **job})
                    inter_ckpts.append({"step": step, "path": str(cdir.relative_to(out_dir)), "checkpoint_sha256": csha})
                    print(
                        f"[ts] {jid} step={step}/{steps} loss={float(loss.detach().item()):.4f} "
                        f"real={diag['diag_loss_real']:.4f} permBef={diag['diag_loss_perm_before_norm']:.4f} "
                        f"H_RM={diag['h_ctx_rankme']:.1f} Y_RM={diag['y_fut_rankme']:.1f} "
                        f"ctxR2={diag['ctx_only_poly3_r2_on_y']:.3f}",
                        flush=True,
                    )
                    tmp_res = resume_path.with_suffix(".pt.tmp")
                    torch.save(
                        {
                            "_fp": fp,
                            "model": model.state_dict(),
                            "ema_model": ema_model.state_dict() if ema_model is not None else None,
                            "optimizer": optimizer.state_dict(),
                            "step": step,
                            "wall_sec": wall_sec + (time.monotonic() - t0),
                            "step_logs": step_logs,
                            "diag_hist": diag_hist,
                            "inter_ckpts": inter_ckpts,
                            "sampler_rng": sampler.rng.bit_generator.state,
                            "mask_rng": mask_rng.bit_generator.state,
                            "py_rng": random.getstate(),
                            "np_rng": np.random.get_state(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                        },
                        tmp_res,
                    )
                    os.replace(tmp_res, resume_path)
            wall_sec += time.monotonic() - t0
        else:
            diag = _compute_shortcut_and_null_diagnostics(model, None, sampler, device=device, n_traj=n_traj)
            diag["step"] = 0
            diag_hist.append(diag)

        _extract_task_features(model, tasks_dir, feat_file, device=device, smoke=args.smoke)
        _atomic_write_json(
            meta_file,
            {
                "_fp": fp,
                "job": job,
                "wall_sec": round(wall_sec, 2),
                "intermediate_checkpoints": inter_ckpts,
                "diag_hist": diag_hist,
                "step_logs": step_logs,
            },
        )
        if resume_path.exists():
            resume_path.unlink()
        print(f"[ts] Completed {jid} in {wall_sec:.1f}s -> {feat_file.name}", flush=True)


# ---------------------------------------------------------------------------
# Offline CPU Evaluation: Query-Clustered Paired Bootstrap & Matched Readouts
# ---------------------------------------------------------------------------
def _boom_metrics_from_preds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persist: np.ndarray,
    groups: np.ndarray,
    eps_q: float = 1e-8,
) -> dict[str, Any]:
    win_err = np.abs(y_true - y_pred).mean(axis=1)
    per_err = np.abs(y_true - y_persist).mean(axis=1)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    q_mae = np.bincount(inv, weights=win_err) / counts
    q_per = np.bincount(inv, weights=per_err) / counts
    log_ratio = np.log((q_mae + eps_q) / (q_per + eps_q))

    # Leave-worst-persistence-query-out sensitivity
    worst_q = int(np.argmax(q_per))
    keep_q = np.ones(len(uniq_g), dtype=bool)
    keep_q[worst_q] = False

    # Horizon slices: 1-8, 9-32, 33-64
    slices = {}
    for label, sl in (("h1_8", slice(0, 8)), ("h9_32", slice(8, 32)), ("h33_64", slice(32, 64))):
        w_s = np.abs(y_true[:, sl] - y_pred[:, sl]).mean(axis=1)
        p_s = np.abs(y_true[:, sl] - y_persist[:, sl]).mean(axis=1)
        qm_s = np.bincount(inv, weights=w_s) / counts
        qp_s = np.bincount(inv, weights=p_s) / counts
        slices[label] = {
            "mean_log_mae_ratio": float(np.mean(np.log((qm_s + eps_q) / (qp_s + eps_q)))),
            "median_win_mae": float(np.median(w_s)),
            "query_mean_mae": float(qm_s.mean()),
        }

    return {
        "mean_log_mae_ratio": float(log_ratio.mean()),
        "median_win_mae": float(np.median(win_err)),
        "query_mean_mae": float(q_mae.mean()),
        "query_median_mae": float(np.median(q_mae)),
        "lwo_query_mean_mae": float(q_mae[keep_q].mean()) if keep_q.any() else float(q_mae.mean()),
        "lwo_mean_log_mae_ratio": float(log_ratio[keep_q].mean()) if keep_q.any() else float(log_ratio.mean()),
        "pct_queries_better_than_persist": float(np.mean(q_mae < q_per)),
        "horizon_slices": slices,
        "_win_err": win_err,
        "_q_mae": q_mae,
        "_log_ratio": log_ratio,
    }


def _query_clustered_paired_ci(
    win_err_a: np.ndarray,
    win_err_b: np.ndarray,
    q_mae_a: np.ndarray,
    q_mae_b: np.ndarray,
    log_ratio_a: np.ndarray,
    log_ratio_b: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Resample whole BOOM queries with replacement for ALL endpoints (log ratio, median, query-mean)."""
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    q_n = len(uniq_g)
    q_win_idx = [np.flatnonzero(groups == g) for g in uniq_g]

    d_log = np.empty(n_boot, dtype=np.float64)
    d_med = np.empty(n_boot, dtype=np.float64)
    d_qmean = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, q_n, size=q_n)
        d_log[b] = float(log_ratio_a[draw].mean() - log_ratio_b[draw].mean())
        d_qmean[b] = float(q_mae_a[draw].mean() - q_mae_b[draw].mean())
        w_idx = np.concatenate([q_win_idx[i] for i in draw])
        d_med[b] = float(np.median(win_err_a[w_idx]) - np.median(win_err_b[w_idx]))

    def _pack(pt_a: float, pt_b: float, arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"point_a": pt_a, "point_b": pt_b, "diff": float(pt_a - pt_b), "ci95_lo": float(lo), "ci95_hi": float(hi)}

    return {
        "mean_log_mae_ratio": _pack(float(log_ratio_a.mean()), float(log_ratio_b.mean()), d_log),
        "median_win_mae": _pack(float(np.median(win_err_a)), float(np.median(win_err_b)), d_med),
        "query_mean_mae": _pack(float(q_mae_a.mean()), float(q_mae_b.mean()), d_qmean),
    }


def _fit_select_boom_readout(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    g_dev: np.ndarray,
    p_dev: np.ndarray,
    x_test: np.ndarray,
    p_fit: np.ndarray,
    p_test: np.ndarray,
    *,
    mode: str,
    alpha_grid: tuple[float, ...] = RIDGE_ALPHA_GRID,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit readout strictly on fit, select alpha strictly on dev by mean log MAE ratio."""
    sc = StandardScaler().fit(x_fit.astype(np.float64))
    xf = sc.transform(x_fit.astype(np.float64))
    xd = sc.transform(x_dev.astype(np.float64))
    xt = sc.transform(x_test.astype(np.float64))

    if mode == "residual_ridge":
        target_fit = y_fit - p_fit
        best_a, best_score = float("inf"), float("inf")
        best_pred_te = p_test.copy()
        for a in alpha_grid:
            if math.isinf(a):
                pred_d = p_dev.copy()
                pred_t = p_test.copy()
            else:
                reg = Ridge(alpha=float(a)).fit(xf, target_fit)
                pred_d = p_dev + reg.predict(xd)
                pred_t = p_test + reg.predict(xt)
            score = _boom_metrics_from_preds(y_dev, pred_d, p_dev, g_dev)["mean_log_mae_ratio"]
            if score < best_score:
                best_score, best_a, best_pred_te = score, float(a), pred_t
        return best_pred_te, {"best_alpha": "inf" if math.isinf(best_a) else best_a, "dev_log_mae_ratio": best_score}

    if mode == "residual_asinh_ridge":
        # Smooth heavy-tail robust target transform on residual: asinh(y - x_last)
        target_fit = np.arcsinh(y_fit - p_fit)
        best_a, best_score = float("inf"), float("inf")
        best_pred_te = p_test.copy()
        for a in alpha_grid:
            if math.isinf(a):
                pred_d = p_dev.copy()
                pred_t = p_test.copy()
            else:
                reg = Ridge(alpha=float(a)).fit(xf, target_fit)
                pred_d = p_dev + np.sinh(np.clip(reg.predict(xd), -10.0, 10.0))
                pred_t = p_test + np.sinh(np.clip(reg.predict(xt), -10.0, 10.0))
            score = _boom_metrics_from_preds(y_dev, pred_d, p_dev, g_dev)["mean_log_mae_ratio"]
            if score < best_score:
                best_score, best_a, best_pred_te = score, float(a), pred_t
        return best_pred_te, {"best_alpha": "inf" if math.isinf(best_a) else best_a, "dev_log_mae_ratio": best_score}

    if mode == "residual_huber":
        # Per-horizon HuberRegressor on mean residual (lightweight robust L1-like fit)
        target_fit = y_fit - p_fit
        best_a, best_score = 100.0, float("inf")
        best_pred_te = p_test.copy()
        for a in (1.0, 10.0, 100.0, 1e3, float("inf")):
            if math.isinf(a):
                pred_d = p_dev.copy()
                pred_t = p_test.copy()
            else:
                # Fit compact 4-horizon-block Huber (16-step means) to keep CPU fast & well-regularized
                pred_d = p_dev.copy()
                pred_t = p_test.copy()
                for blk in range(4):
                    s0, s1 = blk * 16, (blk + 1) * 16
                    hb = HuberRegressor(alpha=float(a), max_iter=300).fit(xf, target_fit[:, s0:s1].mean(axis=1))
                    pred_d[:, s0:s1] += hb.predict(xd)[:, None]
                    pred_t[:, s0:s1] += hb.predict(xt)[:, None]
            score = _boom_metrics_from_preds(y_dev, pred_d, p_dev, g_dev)["mean_log_mae_ratio"]
            if score < best_score:
                best_score, best_a, best_pred_te = score, float(a), pred_t
        return best_pred_te, {"best_alpha": "inf" if math.isinf(best_a) else best_a, "dev_log_mae_ratio": best_score}

    # Direct Ridge or Augmented Ridge (finite alpha only)
    best_a, best_score = 10.0, float("inf")
    best_pred_te = np.zeros_like(p_test)
    for a in alpha_grid:
        if math.isinf(a):
            continue
        reg = Ridge(alpha=float(a)).fit(xf, y_fit)
        pred_d = reg.predict(xd)
        score = _boom_metrics_from_preds(y_dev, pred_d, p_dev, g_dev)["mean_log_mae_ratio"]
        if score < best_score:
            best_score, best_a, best_pred_te = score, float(a), reg.predict(xt)
    return best_pred_te, {"best_alpha": best_a, "dev_log_mae_ratio": best_score}


def _eval_transfer_tasks(feat_npz: Any, tasks_dir: Path) -> dict[str, Any]:
    """Evaluate secondary 1D TS transfer tasks: CauKer, sine_frequency_hz, rare, and 12 UCR sets."""
    out: dict[str, Any] = {}

    def _load_split(task: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(tasks_dir / f"{task}.{split}.npz") as f:
            y = f["y"]
        keep_path = tasks_dir / f"{task}.{split}.keep.npy"
        keep = (
            np.load(keep_path)
            if (not task.startswith("ucr_")) and keep_path.exists()
            else np.ones(len(y), dtype=bool)
        )
        x = feat_npz[f"{task}.{split}__L8"]
        return x[keep], y[keep], keep

    # 1. CauKer forecasting (MAE, secondary)
    if "cauker.fit__L8" in feat_npz:
        xf, yf, _ = _load_split("cauker", "fit")
        xd, yd, _ = _load_split("cauker", "dev")
        xt, yt, _ = _load_split("cauker", "test")
        sc = StandardScaler().fit(xf)
        best_a, best_mae = 10.0, float("inf")
        for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
            m = Ridge(alpha=a).fit(sc.transform(xf), yf)
            mae = float(np.abs(yd - m.predict(sc.transform(xd))).mean())
            if mae < best_mae:
                best_mae, best_a = mae, a
        pred = Ridge(alpha=best_a).fit(sc.transform(xf), yf).predict(sc.transform(xt))
        out["cauker_direct_mae"] = float(np.abs(yt - pred).mean())

    # 2. Sine frequency regression (Hz MAE)
    if "sine_frequency_hz.fit__L8" in feat_npz:
        xf, yf, _ = _load_split("sine_frequency_hz", "fit")
        xd, yd, _ = _load_split("sine_frequency_hz", "dev")
        xt, yt, _ = _load_split("sine_frequency_hz", "test")
        sc = StandardScaler().fit(xf)
        best_a, best_mae = 10.0, float("inf")
        for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
            m = Ridge(alpha=a).fit(sc.transform(xf), yf)
            mae = float(np.abs(yd - m.predict(sc.transform(xd))).mean())
            if mae < best_mae:
                best_mae, best_a = mae, a
        pred = Ridge(alpha=best_a).fit(sc.transform(xf), yf).predict(sc.transform(xt))
        out["sine_freq_mae_hz"] = float(np.abs(yt - pred).mean())

    # 3. Rare spike macro-F1 (both fixed L8 mean and max-abs event pooling)
    if "rare.fit__L8" in feat_npz:
        for pool_k, out_k in (("L8", "rare_mean_macro_f1"), ("event", "rare_event_macro_f1")):
            with np.load(tasks_dir / "rare.fit.npz") as f:
                yf = f["y"][np.load(tasks_dir / "rare.fit.keep.npy")]
            with np.load(tasks_dir / "rare.dev.npz") as f:
                yd = f["y"][np.load(tasks_dir / "rare.dev.keep.npy")]
            with np.load(tasks_dir / "rare.test.npz") as f:
                yt = f["y"][np.load(tasks_dir / "rare.test.keep.npy")]
            xf = feat_npz[f"rare.fit__{pool_k}"][np.load(tasks_dir / "rare.fit.keep.npy")]
            xd = feat_npz[f"rare.dev__{pool_k}"][np.load(tasks_dir / "rare.dev.keep.npy")]
            xt = feat_npz[f"rare.test__{pool_k}"][np.load(tasks_dir / "rare.test.keep.npy")]
            sc = StandardScaler().fit(xf)
            best_c, best_f1 = 1.0, -1.0
            for c_v in (0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c_v, max_iter=800, class_weight="balanced").fit(sc.transform(xf), yf)
                f1 = float(f1_score(yd, clf.predict(sc.transform(xd)), average="macro", zero_division=0))
                if f1 > best_f1:
                    best_f1, best_c = f1, c_v
            clf = LogisticRegression(C=best_c, max_iter=800, class_weight="balanced").fit(sc.transform(xf), yf)
            out[out_k] = float(f1_score(yt, clf.predict(sc.transform(xt)), average="macro", zero_division=0))

    # 4. 12-dataset UCR equal-weight mean accuracy
    ucr_accs: dict[str, float] = {}
    for p in sorted(tasks_dir.glob("ucr_*.fit.npz")):
        stem = p.name.replace(".fit.npz", "")
        if f"{stem}.fit__L8" not in feat_npz:
            continue
        xf, yf, _ = _load_split(stem, "fit")
        xd, yd, _ = _load_split(stem, "dev")
        xt, yt, _ = _load_split(stem, "test")
        sc = StandardScaler().fit(xf)
        best_c, best_acc = 1.0, -1.0
        for c_v in (0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c_v, max_iter=800).fit(sc.transform(xf), yf)
            acc = float(np.mean(clf.predict(sc.transform(xd)) == yd))
            if acc > best_acc:
                best_acc, best_c = acc, c_v
        clf = LogisticRegression(C=best_c, max_iter=800).fit(sc.transform(xf), yf)
        ucr_accs[stem] = float(np.mean(clf.predict(sc.transform(xt)) == yt))
    if ucr_accs:
        out["ucr_mean_acc"] = float(np.mean(list(ucr_accs.values())))
        out["ucr_per_dataset"] = ucr_accs
    return out


def run_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    tasks_dir = Path(args.tasks_dir)
    feat_dir = out_dir / "features"
    meta_dir = out_dir / "train_meta"
    n_boot = 200 if args.smoke else 2000

    # Load BOOM fit/dev/test
    if args.smoke:
        rng = np.random.default_rng(77)
        splits = {}
        for sp, n, nq in (("fit", 48, 8), ("dev", 32, 8), ("test", 48, 12)):
            x = rng.standard_normal((n, CTX_LEN)).astype(np.float64)
            last = (x[:, -1] - x.mean(1)) / x.std(1)
            y = np.repeat(last[:, None], FUT_LEN, axis=1) + 0.3 * rng.standard_normal((n, FUT_LEN))
            g = np.array([f"q{i % nq:02d}" for i in range(n)])
            splits[sp] = {"x": x, "y": y, "group": g, "persist": np.repeat(last[:, None], FUT_LEN, axis=1)}
    else:
        splits = {}
        for sp in ("fit", "dev", "test"):
            keep = np.load(tasks_dir / f"boom.{sp}.keep.npy")
            with np.load(tasks_dir / f"boom.{sp}.npz") as f:
                x = f["x"][keep].astype(np.float64)
                y = f["y"][keep].astype(np.float64)
                g = f["group"][keep]
            last = (x[:, -1] - x.mean(1)) / np.maximum(x.std(1), 1e-12)
            splits[sp] = {"x": x, "y": y, "group": g, "persist": np.repeat(last[:, None], FUT_LEN, axis=1), "keep": keep}

    y_fit, y_dev, y_test = splits["fit"]["y"], splits["dev"]["y"], splits["test"]["y"]
    g_dev, g_test = splits["dev"]["group"], splits["test"]["group"]
    p_fit, p_dev, p_test = splits["fit"]["persist"], splits["dev"]["persist"], splits["test"]["persist"]

    # Classical baselines: persistence, context_mean, raw-context Ridge (direct & residual), catch22
    persist_m = _boom_metrics_from_preds(y_test, p_test, p_test, g_test)
    cmean_m = _boom_metrics_from_preds(y_test, np.zeros_like(p_test), p_test, g_test)

    classical_report: dict[str, Any] = {
        "persistence": {k: v for k, v in persist_m.items() if not k.startswith("_")},
        "context_mean": {k: v for k, v in cmean_m.items() if not k.startswith("_")},
    }
    raw_fit = _zscore_rows(splits["fit"]["x"])
    raw_dev = _zscore_rows(splits["dev"]["x"])
    raw_test = _zscore_rows(splits["test"]["x"])
    raw_store: dict[str, dict[str, Any]] = {}
    for rmode in ("residual_ridge", "direct_ridge", "residual_asinh_ridge"):
        pred_te, rinfo = _fit_select_boom_readout(
            raw_fit, y_fit, raw_dev, y_dev, g_dev, p_dev, raw_test, p_fit, p_test, mode=rmode
        )
        bm = _boom_metrics_from_preds(y_test, pred_te, p_test, g_test)
        raw_store[rmode] = bm
        classical_report[f"raw_{rmode}"] = {**rinfo, **{k: v for k, v in bm.items() if not k.startswith("_")}}

    # Optional catch22 classical baseline
    try:
        import pycatch22

        def _c22(arr: np.ndarray) -> np.ndarray:
            rows = [pycatch22.catch22_all(row.tolist())["values"] for row in arr]
            return np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        c22_fit, c22_dev, c22_test = _c22(raw_fit), _c22(raw_dev), _c22(raw_test)
        for rmode in ("residual_ridge", "direct_ridge"):
            pred_te, rinfo = _fit_select_boom_readout(
                c22_fit, y_fit, c22_dev, y_dev, g_dev, p_dev, c22_test, p_fit, p_test, mode=rmode
            )
            bm = _boom_metrics_from_preds(y_test, pred_te, p_test, g_test)
            classical_report[f"catch22_{rmode}"] = {**rinfo, **{k: v for k, v in bm.items() if not k.startswith("_")}}
    except Exception as exc:
        if not args.smoke:
            raise RuntimeError(f"Mandatory pycatch22 classical baseline failed: {exc}") from exc
        classical_report["catch22_skipped"] = str(exc)

    # Neural arms
    runs_report: dict[str, Any] = {}
    primary_store: dict[str, dict[str, Any]] = {}  # jid -> fixed L8 residual_ridge metrics w/ raw arrays
    direct_store: dict[str, dict[str, Any]] = {}

    for feat_file in sorted(feat_dir.glob("*.npz")):
        jid = feat_file.stem
        meta = json.loads((meta_dir / f"{jid}.json").read_text())
        fz = np.load(feat_file)

        def _get_boom_feat(sp: str, pool: str, _fz: Any = fz) -> np.ndarray:
            arr = _fz[f"boom.{sp}__{pool}"]
            return arr[splits[sp]["keep"]] if "keep" in splits[sp] else arr

        arm_boom: dict[str, Any] = {}
        # 1. Primary fixed L8 mean across all 4 readout families
        xf_l8, xd_l8, xt_l8 = _get_boom_feat("fit", "L8"), _get_boom_feat("dev", "L8"), _get_boom_feat("test", "L8")
        for rmode in ("residual_ridge", "direct_ridge", "residual_asinh_ridge", "residual_huber"):
            pred_te, rinfo = _fit_select_boom_readout(
                xf_l8, y_fit, xd_l8, y_dev, g_dev, p_dev, xt_l8, p_fit, p_test, mode=rmode
            )
            bm = _boom_metrics_from_preds(y_test, pred_te, p_test, g_test)
            arm_boom[f"L8_{rmode}"] = {**rinfo, **{k: v for k, v in bm.items() if not k.startswith("_")}}
            if rmode == "residual_ridge":
                primary_store[jid] = bm
            elif rmode == "direct_ridge":
                direct_store[jid] = bm

        # Augmented Ridge [L8, x_last]
        aug_f = np.hstack([xf_l8, p_fit[:, :1]])
        aug_d = np.hstack([xd_l8, p_dev[:, :1]])
        aug_t = np.hstack([xt_l8, p_test[:, :1]])
        pred_aug, rinfo_aug = _fit_select_boom_readout(
            aug_f, y_fit, aug_d, y_dev, g_dev, p_dev, aug_t, p_fit, p_test, mode="direct_ridge"
        )
        bm_aug = _boom_metrics_from_preds(y_test, pred_aug, p_test, g_test)
        arm_boom["L8_augmented_ridge"] = {**rinfo_aug, **{k: v for k, v in bm_aug.items() if not k.startswith("_")}}

        # 2. Dev-selected backbone pooling across {L8, last, recent} (fair across ALL 5 arms)
        best_pool, best_dev_s, best_pool_te = "L8", float("inf"), None
        for pool in ("L8", "last", "recent"):
            pred_p, info_p = _fit_select_boom_readout(
                _get_boom_feat("fit", pool), y_fit,
                _get_boom_feat("dev", pool), y_dev, g_dev, p_dev,
                _get_boom_feat("test", pool), p_fit, p_test,
                mode="residual_ridge",
            )
            if info_p["dev_log_mae_ratio"] < best_dev_s:
                best_dev_s = info_p["dev_log_mae_ratio"]
                best_pool = pool
                best_pool_te = (pred_p, info_p)
        assert best_pool_te is not None
        bm_devpool = _boom_metrics_from_preds(y_test, best_pool_te[0], p_test, g_test)
        arm_boom["dev_selected_pool_residual_ridge"] = {
            "selected_pool": best_pool,
            **best_pool_te[1],
            **{k: v for k, v in bm_devpool.items() if not k.startswith("_")},
        }

        # 3. Auxiliary pred_head readout (predictive arms only, clearly separated)
        if meta["job"]["arm"] not in ("multiview_mmse_lw", "random_init"):
            pred_ph, info_ph = _fit_select_boom_readout(
                _get_boom_feat("fit", "pred_head"), y_fit,
                _get_boom_feat("dev", "pred_head"), y_dev, g_dev, p_dev,
                _get_boom_feat("test", "pred_head"), p_fit, p_test,
                mode="residual_ridge",
            )
            bm_ph = _boom_metrics_from_preds(y_test, pred_ph, p_test, g_test)
            arm_boom["aux_pred_head_residual_ridge"] = {
                **info_ph,
                **{k: v for k, v in bm_ph.items() if not k.startswith("_")},
            }

        transfer = {} if args.smoke else _eval_transfer_tasks(fz, tasks_dir)
        runs_report[jid] = {
            "job": meta["job"],
            "wall_sec": meta["wall_sec"],
            "intermediate_checkpoints": meta["intermediate_checkpoints"],
            "final_diag": meta["diag_hist"][-1] if meta["diag_hist"] else {},
            "boom": arm_boom,
            "transfer": transfer,
        }
        p_m = arm_boom["L8_residual_ridge"]
        d_m = arm_boom["L8_direct_ridge"]
        print(
            f"[ts-eval] {jid}: resLogR={p_m['mean_log_mae_ratio']:+.4f} resMed={p_m['median_win_mae']:.4f} "
            f"resQMean={p_m['query_mean_mae']:.3f} | dirLogR={d_m['mean_log_mae_ratio']:+.4f} dirMed={d_m['median_win_mae']:.4f}",
            flush=True,
        )

    # Query-clustered paired bootstrap 95% CIs per seed
    contrasts: dict[str, Any] = {}
    by_seed: dict[int, dict[str, str]] = {}
    for jid, r in runs_report.items():
        by_seed.setdefault(int(r["job"]["seed"]), {})[r["job"]["arm"]] = jid

    for seed, arms_map in sorted(by_seed.items()):
        s_key = f"s{seed}"
        contrasts[s_key] = {}
        # Vs persistence and raw residual Ridge for every arm
        for arm_name, jid in arms_map.items():
            bm = primary_store[jid]
            contrasts[s_key][f"{arm_name}_vs_persistence"] = _query_clustered_paired_ci(
                bm["_win_err"], persist_m["_win_err"], bm["_q_mae"], persist_m["_q_mae"],
                bm["_log_ratio"], persist_m["_log_ratio"], g_test, n_boot=n_boot, seed=seed + 10,
            )
            rbm = raw_store["residual_ridge"]
            contrasts[s_key][f"{arm_name}_vs_raw_residual_ridge"] = _query_clustered_paired_ci(
                bm["_win_err"], rbm["_win_err"], bm["_q_mae"], rbm["_q_mae"],
                bm["_log_ratio"], rbm["_log_ratio"], g_test, n_boot=n_boot, seed=seed + 20,
            )
        # Pairwise neural arm contrasts
        for a_arm, b_arm in [
            ("pred_pillai_live", "pred_between_live"),
            ("pred_pillai_live", "random_init"),
            ("pred_pillai_live", "multiview_mmse_lw"),
            ("pred_pillai_live", "pred_mse_ema"),
            ("pred_pillai_live", "pred_pillai_ema"),
            ("pred_pillai_live_cluster", "pred_pillai_live"),
            ("pred_pillai_ema", "pred_mse_ema"),
        ]:
            if a_arm in arms_map and b_arm in arms_map:
                ja, jb = arms_map[a_arm], arms_map[b_arm]
                contrasts[s_key][f"{a_arm}_vs_{b_arm}__L8_residual"] = _query_clustered_paired_ci(
                    primary_store[ja]["_win_err"], primary_store[jb]["_win_err"],
                    primary_store[ja]["_q_mae"], primary_store[jb]["_q_mae"],
                    primary_store[ja]["_log_ratio"], primary_store[jb]["_log_ratio"],
                    g_test, n_boot=n_boot, seed=seed + 30,
                )
                contrasts[s_key][f"{a_arm}_vs_{b_arm}__L8_direct"] = _query_clustered_paired_ci(
                    direct_store[ja]["_win_err"], direct_store[jb]["_win_err"],
                    direct_store[ja]["_q_mae"], direct_store[jb]["_q_mae"],
                    direct_store[ja]["_log_ratio"], direct_store[jb]["_log_ratio"],
                    g_test, n_boot=n_boot, seed=seed + 40,
                )

    _atomic_write_json(
        out_dir / "boom_track_b_eval.json",
        {
            "classical": classical_report,
            "runs": runs_report,
            "paired_contrasts": contrasts,
        },
    )
    print(f"[ts-eval] Wrote {out_dir / 'boom_track_b_eval.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B BOOM 1D TS Predictive Pillai SNR benchmark.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("prepare", "train", "eval"):
        p = sub.add_parser(cmd)
        p.add_argument("--boom-cache-dir", required=True)
        p.add_argument("--tasks-dir", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--only-ids", default="")
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_screened_boom_manifest(Path(args.boom_cache_dir), Path(args.tasks_dir), Path(args.output), smoke=args.smoke)
    elif args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()

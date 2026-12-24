"""Stage 1 exploratory audit of the 27 trained BERT-base projector runs (Issue #29 / PR #35).

Zero new SSL backbone training and zero neural TS-text pairs (CPU-only text diagnostic probes
trained strictly inside `fit`). Two subcommands:
  1. `extract`: FP32 inference-only extraction of pre-head encoder CLS (H, including L4/L8/L12
     intermediate layers on `val`) and post-head features (Z = g(H)) across SSL-train, `fit`,
     `val`, and hard-competitor galleries (`gradient_gallery` dev + heldout), plus live shared
     disk guard, SHA-256 checkpoint verification (`step == 1000`), and BF16 parity verification
     against historical `val/<name>.pt` caches. Never deserializes Dataset v2 `test`.
  2. `analyze`: 100% CPU audit answering:
     (a) H1a / H1b (Information vs. Metric): `raw_cosine`, `center_only` (SSL-train mean),
         `zca_lw_ssl` (SSL-train Ledoit-Wolf ZCA), symmetric bidirectional `linear_ridge_text`
         (extended alpha grid 1e-6..1e4, GroupKFold by `facts`, retrieval-aligned CV), matched
         `linear_infonce_probe` vs. `nonlinear_mlp_probe` (identical symmetric InfoNCE loss,
         grouped split, 3 probe seeds), constructive gap-closure CIs, per-seed contrasts, and
         `familiar` vs. `novel` Dataset v2 `val` 1-factor foils + TF-IDF & permutation nulls.
     (b) H2 & Q1 (PRH Transfer & Head Removal): intrinsic 0-pair `uCKA` and `mutual_knn(k=10)`
         (with permutation null), fit-only common-rank PCA + square Orthogonal Procrustes and
         extended-grid Ridge across BOTH `technical` & `plain` styles, BOTH `text->TS` &
         `TS->text` directions, and BOTH encoder (H) & head-kept (Z), against `MantisV2`, `FFT`,
         `catch22_fft` (fail-closed `pycatch22`), and `random_init_ts` (standardized uniformly on
         `fit`), with 256-block paired bootstrap CIs and PR #26 Gram distortion diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.covariance import LedoitWolf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from torch import Tensor, nn

from benchmarks.common.runtime import compute_rankme_and_pr

from .dataset_v2 import MANIFEST_SHA256, digest
from .evaluate import _l2_normalize
from .gradient_gallery import gallery as hard_gallery
from .paired_v2 import recall as paired_recall

MODEL_ID = "google-bert/bert-base-uncased"
MODEL_REV = "86b5e0934494bd15c9632b12f734a8a67f723594"
SEEDS = (74, 75, 76)
ARMS = (
    "identity_raw",
    "identity_white",
    "fixed_G",
    "haar_rank_G",
    "fixed_static",
    "haar_rank_static",
    "learned_G",
    "fixed_top_G_256",
    "mlp_raw_768_2048_2048_256_LN_GELU",
)
IDENTITY_ARMS = frozenset({"initial", "random", "identity_raw"})
RIDGE_ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
FACTOR_NAMES = ("trend", "wave", "event", "volatility", "background")
BERT_SWEEP_LAYERS = (4, 8, 12)
AUDIT_SCHEMA_VERSION = "stage1-v2-reconciled"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _atomic_save_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_dataset_no_test(
    root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, np.ndarray]]:
    """Verify manifest checksums and load ONLY `ssl`, `fit`, and `val` (never `test`)."""
    manifest = root / "manifest.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("Unexpected Dataset v2 manifest SHA-256")
    files = json.loads(manifest.read_text())["files"]
    for name in ("groups.jsonl", "anchors.npz", "audit.json", "training/ssl.jsonl"):
        if digest(root / name) != files[name]:
            raise ValueError(f"Dataset v2 checksum mismatch for {name}")

    allowed = ("ssl", "fit", "val")
    rows: dict[str, list[dict[str, Any]]] = {s: [] for s in allowed}
    with (root / "groups.jsonl").open() as stream:
        for line in stream:
            # Avoid even decoding `test` rows into Python structures
            if '"split": "test"' in line or '"split":"test"' in line:
                continue
            r = json.loads(line)
            s = r["split"]
            if s in rows:
                rows[s].append(r)

    with np.load(root / "anchors.npz", allow_pickle=False) as z:
        arrays = {
            k: np.array(z[k], copy=True)
            for k in z.files
            if k.startswith(("fit_", "val_"))
        }
    assert not any(k.startswith("test_") for k in arrays), "Test arrays must never be loaded"
    return rows, arrays


def verify_gallery_foils(rows: list[dict[str, Any]]) -> str:
    """Assert foil column k flips ONLY factor k, and return deterministic gallery SHA-256."""
    for i, row in enumerate(rows):
        foils = row["foils"]
        if len(foils) != len(FACTOR_NAMES):
            raise ValueError(f"Row {i} has {len(foils)} foils, expected {len(FACTOR_NAMES)}")
        f_i = row["facts"]
        for k, foil_idx in enumerate(foils):
            f_j = rows[foil_idx]["facts"]
            diffs = [ax for ax in range(len(FACTOR_NAMES)) if f_i[ax] != f_j[ax]]
            if diffs != [k]:
                raise ValueError(
                    f"Gallery row {i} foil col {k} (idx {foil_idx}) flipped axes {diffs}, expected [{k}]"
                )
    raw = json.dumps(rows, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class _CLSWrapper(nn.Module):
    def __init__(self, bert: nn.Module) -> None:
        super().__init__()
        self.model = bert

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        *,
        return_layers: Sequence[int] | None = None,
    ) -> Tensor | dict[int, Tensor]:
        if return_layers is None:
            return self.model(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state[:, 0]
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hs = out.hidden_states
        return {layer: hs[layer][:, 0] for layer in return_layers}


def reconstruct_head_from_state_dict(
    arm: str, head_state: dict[str, Tensor]
) -> nn.Module:
    """Strictly reconstruct projector head from `1.*` state dict. Fails closed on missing keys."""
    if arm in IDENTITY_ARMS:
        if head_state:
            raise ValueError(f"Identity arm {arm!r} unexpectedly has head weights: {list(head_state)}")
        return nn.Identity().eval()
    if not head_state:
        raise ValueError(f"Non-identity arm {arm!r} has empty head_state")

    if arm == "identity_white":
        if "weight" in head_state:
            w = head_state["weight"]
            layer = nn.Linear(w.shape[1], w.shape[0], bias="bias" in head_state)
            layer.load_state_dict(head_state, strict=True)
            return layer.eval()
        if "0.weight" in head_state:
            w = head_state["0.weight"]
            layer = nn.Linear(w.shape[1], w.shape[0], bias="0.bias" in head_state)
            remapped = {k.split(".", 1)[1]: v for k, v in head_state.items()}
            layer.load_state_dict(remapped, strict=True)
            return layer.eval()
        raise ValueError(f"Unrecognized identity_white keys: {list(head_state)}")

    if arm.startswith("mlp"):
        # Infer linear/norm blocks dynamically from sorted integer prefixes
        prefixes = sorted({int(k.split(".", 1)[0]) for k in head_state})
        layers: list[nn.Module] = []
        max_idx = max(prefixes)
        for idx in range(max_idx + 1):
            sub = {
                k.split(".", 1)[1]: v
                for k, v in head_state.items()
                if k.startswith(f"{idx}.")
            }
            if not sub:
                layers.append(nn.GELU())
            elif "running_mean" in sub:
                dim = sub["weight"].shape[0]
                layers.append(nn.BatchNorm1d(dim))
            elif sub["weight"].ndim == 1:
                dim = sub["weight"].shape[0]
                layers.append(nn.LayerNorm(dim))
            elif sub["weight"].ndim == 2:
                w = sub["weight"]
                layers.append(nn.Linear(w.shape[1], w.shape[0], bias="bias" in sub))
            else:
                raise ValueError(f"Unsupported layer {idx} keys in {arm}: {list(sub)}")
        head = nn.Sequential(*layers)
        head.load_state_dict(head_state, strict=True)
        return head.eval()

    # Two-stage linear head: Sequential(white, select)
    if "0.weight" not in head_state or "1.weight" not in head_state:
        raise ValueError(f"Expected 2-stage linear head for {arm!r}, got keys {list(head_state)}")
    w0, w1 = head_state["0.weight"], head_state["1.weight"]
    white = nn.Linear(w0.shape[1], w0.shape[0], bias="0.bias" in head_state)
    select = nn.Linear(w1.shape[1], w1.shape[0], bias="1.bias" in head_state)
    head = nn.Sequential(white, select)
    head.load_state_dict(head_state, strict=True)
    return head.eval()


@torch.no_grad()
def _encode_texts(
    model: _CLSWrapper,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    *,
    batch_size: int = 128,
    use_bf16: bool = False,
    layers: Sequence[int] | None = None,
) -> Tensor | dict[int, Tensor]:
    outs_single: list[Tensor] = []
    outs_multi: dict[int, list[Tensor]] = {l_idx: [] for l_idx in (layers or ())}
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        batch = tokenizer(
            chunk, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        ids = batch.input_ids.to(device)
        mask = batch.attention_mask.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16 and device.type == "cuda",
        ):
            res = model(ids, mask, return_layers=layers)
        if layers is None:
            assert isinstance(res, Tensor)
            outs_single.append(res.float().cpu())
        else:
            assert isinstance(res, dict)
            for l_idx in layers:
                outs_multi[l_idx].append(res[l_idx].float().cpu())
    if layers is None:
        return torch.cat(outs_single, dim=0)
    return {l_idx: torch.cat(outs_multi[l_idx], dim=0) for l_idx in layers}


@torch.no_grad()
def _apply_head(head: nn.Module, x: Tensor, device: torch.device) -> Tensor:
    head = head.to(device).eval()
    outs = []
    for start in range(0, len(x), 256):
        outs.append(head(x[start : start + 256].to(device)).float().cpu())
    return torch.cat(outs, dim=0)


def _check_disk_guard(path: Path, min_free_gib: float) -> dict[str, float]:
    disk = shutil.disk_usage(path)
    info = {
        "disk_total_gib": round(disk.total / (1024**3), 2),
        "disk_used_gib": round(disk.used / (1024**3), 2),
        "disk_free_gib": round(disk.free / (1024**3), 2),
    }
    if info["disk_free_gib"] < min_free_gib:
        raise RuntimeError(
            f"Insufficient free disk at {path}: {info['disk_free_gib']:.2f} GiB < {min_free_gib:.2f} GiB"
        )
    return info


def run_extract(args: argparse.Namespace) -> None:
    """FP32 inference-only extraction for all 29 models (0 training steps, never reads `test`)."""
    from transformers import AutoTokenizer, BertConfig, BertModel

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    data_root = Path(args.dataset_v2)
    source_run = Path(args.source_run)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    disk_before = _check_disk_guard(out_dir, min_free_gib=args.min_free_gib)
    rows, _ = load_dataset_no_test(data_root)
    ssl_n = 32 if args.smoke else args.ssl_fit_size
    rng = np.random.default_rng(74)
    ssl_ids = rng.permutation(len(rows["ssl"]))[:ssl_n].tolist()
    ssl_ids_sha = hashlib.sha256(np.asarray(ssl_ids, dtype=np.int64).tobytes()).hexdigest()

    # Use views 0 and 1 (distinct clean technical and plain views per Dataset v2 contract)
    ssl_0_texts = [rows["ssl"][i]["views"][0] for i in ssl_ids]
    ssl_1_texts = [rows["ssl"][i]["views"][1] for i in ssl_ids]
    val_rows = rows["val"][:32] if args.smoke else rows["val"]
    fit_rows = rows["fit"][:32] if args.smoke else rows["fit"]
    val_0_texts = [r["views"][0] for r in val_rows]
    val_1_texts = [r["views"][1] for r in val_rows]
    fit_0_texts = [r["views"][0] for r in fit_rows]
    fit_1_texts = [r["views"][1] for r in fit_rows]

    dev_full = hard_gallery("dev")
    held_full = hard_gallery("heldout")
    dev_sha = verify_gallery_foils(dev_full)
    held_sha = verify_gallery_foils(held_full)
    dev_gal = dev_full[:32] if args.smoke else dev_full
    held_gal = held_full[:32] if args.smoke else held_full
    dev_0_texts = [r["technical"] for r in dev_gal]
    dev_1_texts = [r["plain"] for r in dev_gal]
    held_0_texts = [r["technical"] for r in held_gal]
    held_1_texts = [r["plain"] for r in held_gal]

    if args.smoke:
        model_names = ["initial", "random", "74-identity_raw", "74-mlp_raw_768_2048_2048_256_LN_GELU"]
    else:
        model_names = ["initial", "random"] + [
            f"{seed}-{arm}" for seed in SEEDS for arm in ARMS
        ]

    tokenizer = (
        None
        if args.smoke
        else AutoTokenizer.from_pretrained(
            MODEL_ID, local_files_only=True, revision=MODEL_REV
        )
    )

    base_meta = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "smoke": bool(args.smoke),
        "precision": "fp32",
        "ssl_fit_size": ssl_n,
        "ssl_fit_ids_sha256": ssl_ids_sha,
        "dev_gallery_sha256": dev_sha,
        "held_gallery_sha256": held_sha,
        "manifest_sha256": MANIFEST_SHA256,
    }
    inventory: dict[str, Any] = {
        **disk_before,
        **base_meta,
        "source_run": str(source_run),
        "models": {},
    }

    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    for name in model_names:
        arm = name.split("-", 1)[1] if "-" in name else name
        out_pt = feat_dir / f"{name}.pt"

        # Resolve expected checkpoint provenance BEFORE checking cache
        ckpt_sha: str | None = None
        ckpt_path: Path | None = None
        if not args.smoke and name not in ("initial", "random"):
            run_folder = source_run / "runs" / name
            run_meta = json.loads((run_folder / "run.json").read_text())
            last_meta = run_meta["intermediate_checkpoints"][-1]
            if int(last_meta.get("step", -1)) != 1000:
                raise ValueError(
                    f"Expected final checkpoint step == 1000 for {name}, got {last_meta.get('step')}"
                )
            ckpt_path = run_folder / last_meta["path"]
            ckpt_sha = digest(ckpt_path)
            if ckpt_sha != last_meta["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {ckpt_path}")

        expected_fp = {**base_meta, "model_name": name, "arm": arm, "ckpt_sha256": ckpt_sha}
        if out_pt.exists():
            cached = torch.load(out_pt, map_location="cpu", weights_only=True)
            if cached.get("_meta") == expected_fp:
                inventory["models"][name] = {
                    "status": "cached_verified",
                    "ckpt_sha256": ckpt_sha,
                    "head_out_dim": int(cached["val_head_0"].shape[1]),
                }
                continue
            raise RuntimeError(
                f"Stale or mismatched cache file at {out_pt}; use a fresh --output directory."
            )

        if args.smoke:
            seed_val = 74 + (zlib.crc32(name.encode("utf-8")) % 10000)
            torch.manual_seed(seed_val)
            d = 32
            hd = 16 if "mlp" in name else d
            feats: dict[str, Any] = {
                "_meta": expected_fp,
                "ssl_0": torch.randn(ssl_n, d),
                "ssl_1": torch.randn(ssl_n, d),
                "ssl_head_0": torch.randn(ssl_n, hd),
                "ssl_head_1": torch.randn(ssl_n, hd),
                "fit_0": torch.randn(len(fit_rows), d),
                "fit_1": torch.randn(len(fit_rows), d),
                "fit_head_0": torch.randn(len(fit_rows), hd),
                "fit_head_1": torch.randn(len(fit_rows), hd),
                "val_0": torch.randn(len(val_rows), d),
                "val_1": torch.randn(len(val_rows), d),
                "val_l4_0": torch.randn(len(val_rows), d),
                "val_l8_0": torch.randn(len(val_rows), d),
                "val_head_0": torch.randn(len(val_rows), hd),
                "val_head_1": torch.randn(len(val_rows), hd),
                "hard_dev_0": torch.randn(len(dev_gal), d),
                "hard_dev_1": torch.randn(len(dev_gal), d),
                "hard_dev_head_0": torch.randn(len(dev_gal), hd),
                "hard_dev_head_1": torch.randn(len(dev_gal), hd),
                "hard_val_0": torch.randn(len(held_gal), d),
                "hard_val_1": torch.randn(len(held_gal), d),
                "hard_val_head_0": torch.randn(len(held_gal), hd),
                "hard_val_head_1": torch.randn(len(held_gal), hd),
            }
            _atomic_save_pt(out_pt, feats)
            inventory["models"][name] = {"status": "smoke_ok", "head_out_dim": hd}
            continue

        # Build exact encoder + head
        bert_cfg = BertConfig.from_pretrained(
            MODEL_ID, local_files_only=True, revision=MODEL_REV
        )
        if name in ("initial", "random"):
            torch.manual_seed(74)
            bert = (
                BertModel(bert_cfg, add_pooling_layer=False)
                if name == "random"
                else BertModel.from_pretrained(
                    MODEL_ID,
                    add_pooling_layer=False,
                    local_files_only=True,
                    revision=MODEL_REV,
                )
            )
            encoder = _CLSWrapper(bert).to(device).eval()
            head: nn.Module = nn.Identity().to(device).eval()
        else:
            assert ckpt_path is not None
            sd = load_file(str(ckpt_path))
            enc_sd = {k[2:]: v for k, v in sd.items() if k.startswith("0.")}
            head_sd = {k[2:]: v for k, v in sd.items() if k.startswith("1.")}
            bert = BertModel(bert_cfg, add_pooling_layer=False)
            encoder = _CLSWrapper(bert)
            encoder.load_state_dict(enc_sd, strict=True)
            encoder = encoder.to(device).eval()
            head = reconstruct_head_from_state_dict(arm, head_sd).to(device).eval()

        # Verify parity against historical BF16 `val/<name>.pt` across all 4 cached splits (32 rows each)
        parity_report: dict[str, float] | None = None
        cached_val_pt = source_run / "val" / f"{name}.pt"
        if cached_val_pt.exists():
            prior = torch.load(cached_val_pt, map_location="cpu", weights_only=True)
            parity_report = {}
            for key, texts in (
                ("fit_0", fit_0_texts[:32]),
                ("fit_1", fit_1_texts[:32]),
                ("val_0", val_0_texts[:32]),
                ("val_1", val_1_texts[:32]),
            ):
                probe_bf16 = _encode_texts(
                    encoder, tokenizer, texts, device, batch_size=64, use_bf16=True
                )
                assert isinstance(probe_bf16, Tensor)
                diff = float((probe_bf16 - prior[key][:32].float()).abs().max().item())
                parity_report[key] = round(diff, 6)
                if diff > 5e-2:
                    raise ValueError(
                        f"BF16 parity mismatch on {name}/{key}: max_diff={diff:.6f}"
                    )

        # Consistent FP32 extraction across ALL splits (never mixing BF16 cached features!)
        ssl_0 = _encode_texts(encoder, tokenizer, ssl_0_texts, device)
        ssl_1 = _encode_texts(encoder, tokenizer, ssl_1_texts, device)
        fit_0 = _encode_texts(encoder, tokenizer, fit_0_texts, device)
        fit_1 = _encode_texts(encoder, tokenizer, fit_1_texts, device)
        val_0_layers = _encode_texts(
            encoder, tokenizer, val_0_texts, device, layers=BERT_SWEEP_LAYERS
        )
        val_1 = _encode_texts(encoder, tokenizer, val_1_texts, device)
        dev_0 = _encode_texts(encoder, tokenizer, dev_0_texts, device)
        dev_1 = _encode_texts(encoder, tokenizer, dev_1_texts, device)
        held_0 = _encode_texts(encoder, tokenizer, held_0_texts, device)
        held_1 = _encode_texts(encoder, tokenizer, held_1_texts, device)

        assert isinstance(ssl_0, Tensor) and isinstance(ssl_1, Tensor)
        assert isinstance(fit_0, Tensor) and isinstance(fit_1, Tensor)
        assert isinstance(val_0_layers, dict) and isinstance(val_1, Tensor)
        assert isinstance(dev_0, Tensor) and isinstance(dev_1, Tensor)
        assert isinstance(held_0, Tensor) and isinstance(held_1, Tensor)
        val_0 = val_0_layers[12]

        feats = {
            "_meta": expected_fp,
            "ssl_0": ssl_0,
            "ssl_1": ssl_1,
            "ssl_head_0": _apply_head(head, ssl_0, device),
            "ssl_head_1": _apply_head(head, ssl_1, device),
            "fit_0": fit_0,
            "fit_1": fit_1,
            "fit_head_0": _apply_head(head, fit_0, device),
            "fit_head_1": _apply_head(head, fit_1, device),
            "val_0": val_0,
            "val_1": val_1,
            "val_l4_0": val_0_layers[4],
            "val_l8_0": val_0_layers[8],
            "val_head_0": _apply_head(head, val_0, device),
            "val_head_1": _apply_head(head, val_1, device),
            "hard_dev_0": dev_0,
            "hard_dev_1": dev_1,
            "hard_dev_head_0": _apply_head(head, dev_0, device),
            "hard_dev_head_1": _apply_head(head, dev_1, device),
            "hard_val_0": held_0,
            "hard_val_1": held_1,
            "hard_val_head_0": _apply_head(head, held_0, device),
            "hard_val_head_1": _apply_head(head, held_1, device),
        }
        _atomic_save_pt(out_pt, feats)
        inventory["models"][name] = {
            "status": "extracted",
            "ckpt_sha256": ckpt_sha,
            "bf16_parity_max_diff": parity_report,
            "head_out_dim": int(feats["val_head_0"].shape[1]),
        }
        print(
            f"[extract] {name}: head_dim={feats['val_head_0'].shape[1]} parity={parity_report}",
            flush=True,
        )

    disk_after = shutil.disk_usage(out_dir)
    inventory["disk_free_after_gib"] = round(disk_after.free / (1024**3), 2)
    _atomic_write_json(out_dir / "inventory.json", inventory)
    print(f"[extract] Done. Free disk: {inventory['disk_free_after_gib']:.2f} GiB", flush=True)


# ---------------------------------------------------------------------------
# Pure-CPU analytical primitives
# ---------------------------------------------------------------------------


def fit_center_only(x_train: np.ndarray) -> np.ndarray:
    return np.asarray(x_train, dtype=np.float64).mean(axis=0, keepdims=True)


def apply_center_only(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - mu).astype(np.float32)


def fit_zca_ledoit_wolf(
    x_train: np.ndarray, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit mean + symmetric Ledoit-Wolf ZCA strictly on training data."""
    x64 = np.asarray(x_train, dtype=np.float64)
    mu = x64.mean(axis=0, keepdims=True)
    xc = x64 - mu
    lw = LedoitWolf(assume_centered=True).fit(xc)
    cov = 0.5 * (lw.covariance_ + lw.covariance_.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, eps)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    return mu, inv_sqrt, float(lw.shrinkage_)


def apply_zca(x: np.ndarray, mu: np.ndarray, w: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float64) - mu) @ w).astype(np.float32)


def _fold_retrieval_r_at_k(pred: np.ndarray, target: np.ndarray, k: int = 1) -> float:
    p = _l2_normalize(pred)
    t = _l2_normalize(target)
    sim = p @ t.T
    diag = np.diag(sim)[:, None]
    higher = (sim > diag).sum(axis=1)
    ties = (sim == diag).sum(axis=1)
    return float(np.clip((k - higher) / ties, 0.0, 1.0).mean())


def _apply_col_zscore(
    tr: np.ndarray, va: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mu = tr.mean(axis=0, keepdims=True)
    sd = tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (tr - mu) / sd, (va - mu) / sd


def fit_centered_cv_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups: Sequence[str],
    *,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    n_splits: int = 5,
    select_k: int = 10,
    standardize_side: str = "none",
) -> dict[str, Any]:
    """Centered Ridge with GroupKFold CV via single thin SVD per fold (exact to ~1e-15, ~500x faster).

    When ``standardize_side`` is ``"x"`` or ``"y"``, column-wise z-scoring is fit strictly inside
    each inner CV training fold before L2-normalization (zero inner-CV standardization leakage),
    then refit on all ``fit`` rows for final coefficients.
    """
    if standardize_side not in ("none", "x", "y"):
        raise ValueError(f"Unsupported standardize_side={standardize_side!r}")
    x_raw = np.asarray(x_train, dtype=np.float64)
    y_raw = np.asarray(y_train, dtype=np.float64)

    uniq_groups = len(set(groups))
    k_folds = min(n_splits, uniq_groups)
    gkf = GroupKFold(n_splits=max(k_folds, 2))
    alpha_scores = {float(a): [] for a in alphas}

    for tr, va in gkf.split(x_raw, y_raw, groups=groups):
        xtr_r, xva_r = x_raw[tr], x_raw[va]
        ytr_r, yva_r = y_raw[tr], y_raw[va]
        if standardize_side == "x":
            xtr_r, xva_r = _apply_col_zscore(xtr_r, xva_r)
        elif standardize_side == "y":
            ytr_r, yva_r = _apply_col_zscore(ytr_r, yva_r)
        xtr_n, xva_n = _l2_normalize(xtr_r), _l2_normalize(xva_r)
        ytr_n, yva_n = _l2_normalize(ytr_r), _l2_normalize(yva_r)
        mx_tr = xtr_n.mean(axis=0, keepdims=True)
        my_tr = ytr_n.mean(axis=0, keepdims=True)
        x_tr = xtr_n - mx_tr
        y_tr = ytr_n - my_tr
        x_va = xva_n - mx_tr
        y_va = yva_n - my_tr
        u, s, vt = np.linalg.svd(x_tr, full_matrices=False)
        uty = u.T @ y_tr
        xva_v = x_va @ vt.T
        for alpha in alphas:
            a_f = float(alpha)
            pred_c = (xva_v * (s / (s**2 + a_f))[None, :]) @ uty
            alpha_scores[a_f].append(_fold_retrieval_r_at_k(pred_c, y_va, k=select_k))

    best_alpha = float(alphas[0])
    best_score = -1e18
    for alpha in alphas:
        a_f = float(alpha)
        mean_score = float(np.mean(alpha_scores[a_f]))
        if mean_score > best_score:
            best_score = mean_score
            best_alpha = a_f

    x_fin, y_fin = x_raw, y_raw
    z_mu_x: np.ndarray | None = None
    z_sd_x: np.ndarray | None = None
    z_mu_y: np.ndarray | None = None
    z_sd_y: np.ndarray | None = None
    if standardize_side == "x":
        z_mu_x = x_fin.mean(axis=0, keepdims=True)
        z_sd_x = np.where(x_fin.std(axis=0, keepdims=True) < 1e-8, 1.0, x_fin.std(axis=0, keepdims=True))
        x_fin = (x_fin - z_mu_x) / z_sd_x
    elif standardize_side == "y":
        z_mu_y = y_fin.mean(axis=0, keepdims=True)
        z_sd_y = np.where(y_fin.std(axis=0, keepdims=True) < 1e-8, 1.0, y_fin.std(axis=0, keepdims=True))
        y_fin = (y_fin - z_mu_y) / z_sd_y

    x_n = _l2_normalize(x_fin)
    y_n = _l2_normalize(y_fin)
    mu_x = x_n.mean(axis=0, keepdims=True)
    mu_y = y_n.mean(axis=0, keepdims=True)
    xc = x_n - mu_x
    yc = y_n - mu_y
    u_f, s_f, vt_f = np.linalg.svd(xc, full_matrices=False)
    coef = (vt_f.T * (s_f / (s_f**2 + best_alpha))[None, :]) @ (u_f.T @ yc)
    return {
        "coef": coef,
        "mu_x": mu_x,
        "mu_y": mu_y,
        "z_mu_x": z_mu_x,
        "z_sd_x": z_sd_x,
        "z_mu_y": z_mu_y,
        "z_sd_y": z_sd_y,
        "alpha": best_alpha,
        "cv_score": best_score,
        "at_lower_bound": best_alpha == float(alphas[0]),
        "at_upper_bound": best_alpha == float(alphas[-1]),
    }


def apply_centered_ridge(
    x: np.ndarray, reg_pack: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted vector in centered target space AND uncentered target space."""
    x_arr = np.asarray(x, dtype=np.float64)
    if reg_pack.get("z_mu_x") is not None and reg_pack.get("z_sd_x") is not None:
        x_arr = (x_arr - reg_pack["z_mu_x"]) / reg_pack["z_sd_x"]
    x_n = _l2_normalize(x_arr)
    pred_c = (x_n - reg_pack["mu_x"]) @ reg_pack["coef"]
    return pred_c.astype(np.float32), (pred_c + reg_pack["mu_y"]).astype(np.float32)


def fit_common_rank_procrustes(
    x_train: np.ndarray, y_train: np.ndarray
) -> dict[str, Any]:
    """Fit-only PCA to common retained rank r <= min(d_x, d_y, n-1) + square orthogonal Procrustes."""
    x_n = _l2_normalize(np.asarray(x_train, dtype=np.float64))
    y_n = _l2_normalize(np.asarray(y_train, dtype=np.float64))
    mu_x = x_n.mean(axis=0, keepdims=True)
    mu_y = y_n.mean(axis=0, keepdims=True)
    xc = x_n - mu_x
    yc = y_n - mu_y

    _, sx, vtx = np.linalg.svd(xc, full_matrices=False)
    _, sy, vty = np.linalg.svd(yc, full_matrices=False)
    tol_x = max(xc.shape) * np.finfo(np.float64).eps * (float(sx[0]) if len(sx) else 1.0)
    tol_y = max(yc.shape) * np.finfo(np.float64).eps * (float(sy[0]) if len(sy) else 1.0)
    rank = int(min((sx > tol_x).sum(), (sy > tol_y).sum()))
    rank = max(rank, 1)

    bx = vtx[:rank].T  # (d_x, rank)
    by = vty[:rank].T  # (d_y, rank)
    x_proj = xc @ bx  # (n, rank)
    y_proj = yc @ by  # (n, rank)

    u, s, vt = np.linalg.svd(x_proj.T @ y_proj, full_matrices=False)
    q = u @ vt  # (rank, rank) exact square orthogonal!
    ls_scale = float(np.sum(s) / max(float(np.sum(x_proj**2)), 1e-12))
    return {
        "mu_x": mu_x,
        "mu_y": mu_y,
        "bx": bx,
        "by": by,
        "q": q,
        "ls_scale": ls_scale,
        "retained_rank": rank,
        "d_in": int(xc.shape[1]),
        "d_out": int(yc.shape[1]),
    }


def apply_common_rank_procrustes(
    x: np.ndarray, y: np.ndarray, proc: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Map x and y into the common centered PCA target subspace (scale-free orthogonal match)."""
    x_n = _l2_normalize(np.asarray(x, dtype=np.float64))
    y_n = _l2_normalize(np.asarray(y, dtype=np.float64))
    pred_sub = ((x_n - proc["mu_x"]) @ proc["bx"]) @ proc["q"]
    targ_sub = (y_n - proc["mu_y"]) @ proc["by"]
    return pred_sub.astype(np.float32), targ_sub.astype(np.float32)


def _grouped_train_val_indices(
    groups: Sequence[str], *, val_frac: float = 0.2, seed: int = 74
) -> tuple[np.ndarray, np.ndarray]:
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_val = max(1, int(round(val_frac * len(uniq))))
    val_groups = {uniq[i] for i in perm[:n_val]}
    tr = np.asarray([i for i, g in enumerate(groups) if g not in val_groups], dtype=np.int64)
    va = np.asarray([i for i, g in enumerate(groups) if g in val_groups], dtype=np.int64)
    if len(tr) < 2 or len(va) < 2:
        n = len(groups)
        idx = np.arange(n)
        return idx, idx
    return tr, va


def fit_contrastive_probe(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    groups: Sequence[str],
    *,
    kind: str,
    seed: int = 74,
    max_epochs: int = 40,
    hidden_dim: int = 512,
) -> tuple[nn.Module, nn.Module]:
    """Matched symmetric contrastive probe (`linear` or `mlp`) with identical loss/split/early-stop.

    Trains two directional heads (t->p and p->t) jointly on symmetric InfoNCE, early-stopped by
    symmetric validation InfoNCE strictly on a grouped split of `fit`.
    """
    torch.manual_seed(seed)
    x_t = F.normalize(torch.as_tensor(x_fit, dtype=torch.float32), dim=-1)
    y_t = F.normalize(torch.as_tensor(y_fit, dtype=torch.float32), dim=-1)
    d = x_t.shape[1]
    tr_idx, va_idx = _grouped_train_val_indices(groups, val_frac=0.2, seed=seed)
    tr_t = torch.as_tensor(tr_idx, dtype=torch.long)
    va_t = torch.as_tensor(va_idx, dtype=torch.long)

    def _make_net() -> nn.Module:
        if kind == "linear":
            return nn.Linear(d, d)
        if kind == "mlp":
            return nn.Sequential(
                nn.Linear(d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, d),
            )
        raise ValueError(f"Unknown probe kind: {kind!r}")

    net_t2p = _make_net()
    net_p2t = _make_net()
    opt = torch.optim.AdamW(
        list(net_t2p.parameters()) + list(net_p2t.parameters()),
        lr=1e-3,
        weight_decay=1e-2,
    )
    bs = min(128, len(tr_t))
    temp = 0.07
    best_val = float("inf")
    best_sd = (
        {k: v.clone() for k, v in net_t2p.state_dict().items()},
        {k: v.clone() for k, v in net_p2t.state_dict().items()},
    )
    gen = torch.Generator().manual_seed(seed)

    def _sym_loss(idx: Tensor) -> Tensor:
        p_t2p = F.normalize(net_t2p(x_t[idx]), dim=-1)
        p_p2t = F.normalize(net_p2t(y_t[idx]), dim=-1)
        l_fwd = (p_t2p @ y_t[idx].T) / temp
        l_rev = (p_p2t @ x_t[idx].T) / temp
        labels = torch.arange(len(idx))
        return 0.25 * (
            F.cross_entropy(l_fwd, labels)
            + F.cross_entropy(l_fwd.T, labels)
            + F.cross_entropy(l_rev, labels)
            + F.cross_entropy(l_rev.T, labels)
        )

    for _ in range(max_epochs):
        net_t2p.train()
        net_p2t.train()
        order = tr_t[torch.randperm(len(tr_t), generator=gen)]
        for start in range(0, len(order), bs):
            idx = order[start : start + bs]
            if len(idx) < 2:
                continue
            loss = _sym_loss(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()

        net_t2p.eval()
        net_p2t.eval()
        with torch.no_grad():
            vloss = float(_sym_loss(va_t).item())
        if vloss < best_val:
            best_val = vloss
            best_sd = (
                {k: v.clone() for k, v in net_t2p.state_dict().items()},
                {k: v.clone() for k, v in net_p2t.state_dict().items()},
            )

    net_t2p.load_state_dict(best_sd[0])
    net_p2t.load_state_dict(best_sd[1])
    return net_t2p.eval(), net_p2t.eval()


@torch.no_grad()
def apply_probe_net(net: nn.Module, x: np.ndarray) -> np.ndarray:
    x_t = F.normalize(torch.as_tensor(x, dtype=torch.float32), dim=-1)
    return net(x_t).numpy()


def exact_tie_aware_mrr(higher: np.ndarray, ties: np.ndarray) -> np.ndarray:
    """Exact expected reciprocal rank under uniform random tie-breaking: mean(1/r for r in [h+1, h+t])."""
    out = np.empty(len(higher), dtype=np.float64)
    for i in range(len(higher)):
        h = int(higher[i])
        t = int(ties[i])
        out[i] = float(np.mean(1.0 / np.arange(h + 1, h + t + 1, dtype=np.float64)))
    return out


def score_hard_gallery_directional(
    sim_fwd: np.ndarray,
    sim_rev: np.ndarray,
    foils: Sequence[Sequence[int]],
    blocks: Sequence[int],
) -> dict[str, Any]:
    """Score retrieval + exact 1-factor foil accuracy using explicit forward and reverse similarity matrices."""
    foils_arr = np.asarray(foils, dtype=np.int64)

    def _dir_metrics(s: np.ndarray) -> dict[str, np.ndarray]:
        diag = np.diag(s)[:, None]
        higher = (s > diag).sum(axis=1)
        ties = (s == diag).sum(axis=1)
        r1 = np.clip((1.0 - higher) / ties, 0.0, 1.0)
        r10 = np.clip((10.0 - higher) / ties, 0.0, 1.0)
        mrr = exact_tie_aware_mrr(higher, ties)
        foil_scores = np.take_along_axis(s, foils_arr, axis=1)
        margins = diag - foil_scores
        foil_acc = (margins > 0).astype(np.float64) + 0.5 * (margins == 0).astype(np.float64)
        return {"r1": r1, "r10": r10, "mrr": mrr, "foil_acc": foil_acc, "margins": margins}

    fwd = _dir_metrics(sim_fwd)
    rev = _dir_metrics(sim_rev)
    r1_row = 0.5 * (fwd["r1"] + rev["r1"])
    r10_row = 0.5 * (fwd["r10"] + rev["r10"])
    mrr_row = 0.5 * (fwd["mrr"] + rev["mrr"])
    foil_row = 0.5 * (fwd["foil_acc"] + rev["foil_acc"])
    margin_row = 0.5 * (fwd["margins"] + rev["margins"])

    return {
        "r_at_1": float(r1_row.mean()),
        "r_at_1_fwd": float(fwd["r1"].mean()),
        "r_at_1_rev": float(rev["r1"].mean()),
        "r_at_10": float(r10_row.mean()),
        "mrr": float(mrr_row.mean()),
        "foil_acc_overall": float(foil_row.mean()),
        "foil_acc_by_factor": {
            FACTOR_NAMES[k]: float(foil_row[:, k].mean()) for k in range(foil_row.shape[1])
        },
        "foil_margin_by_factor": {
            FACTOR_NAMES[k]: float(margin_row[:, k].mean()) for k in range(margin_row.shape[1])
        },
        "_per_row_r1": r1_row,
        "_per_row_mrr": mrr_row,
        "_per_row_foil": foil_row.mean(axis=1),
        "_blocks": np.asarray(blocks, dtype=np.int64),
    }


def score_val_one_factor_foils(
    sim_fwd: np.ndarray, sim_rev: np.ndarray, val_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate 1-factor competitor accuracy inside Dataset v2 `val`, stratified by familiar/novel."""
    facts = [r["facts"].split() for r in val_rows]
    scopes = [r["scope"] for r in val_rows]
    n = len(facts)
    per_row_acc: dict[str, list[float]] = {"all": [], "familiar": [], "novel": []}
    per_factor: dict[int, list[float]] = {k: [] for k in range(5)}
    n_pairs = 0
    for i in range(n):
        row_wins = []
        for j in range(n):
            if i == j:
                continue
            diffs = [k for k in range(5) if facts[i][k] != facts[j][k]]
            if len(diffs) == 1:
                n_pairs += 1
                w_fwd = 1.0 if sim_fwd[i, i] > sim_fwd[i, j] else (0.5 if sim_fwd[i, i] == sim_fwd[i, j] else 0.0)
                w_rev = 1.0 if sim_rev[i, i] > sim_rev[i, j] else (0.5 if sim_rev[i, i] == sim_rev[i, j] else 0.0)
                w = 0.5 * (w_fwd + w_rev)
                row_wins.append(w)
                per_factor[diffs[0]].append(w)
        if row_wins:
            m = float(np.mean(row_wins))
            per_row_acc["all"].append(m)
            if scopes[i] in per_row_acc:
                per_row_acc[scopes[i]].append(m)
    return {
        "n_one_factor_pairs": n_pairs,
        "eligible_queries": len(per_row_acc["all"]),
        "foil_acc_macro_query": float(np.mean(per_row_acc["all"])) if per_row_acc["all"] else None,
        "foil_acc_familiar": float(np.mean(per_row_acc["familiar"])) if per_row_acc["familiar"] else None,
        "foil_acc_novel": float(np.mean(per_row_acc["novel"])) if per_row_acc["novel"] else None,
        "foil_acc_by_factor": {
            FACTOR_NAMES[k]: (float(np.mean(v)) if v else None) for k, v in per_factor.items()
        },
        "foil_counts_by_factor": {FACTOR_NAMES[k]: len(v) for k, v in per_factor.items()},
    }


def unbiased_cka(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    k_mat = x @ x.T
    l_mat = y @ y.T
    np.fill_diagonal(k_mat, 0.0)
    np.fill_diagonal(l_mat, 0.0)
    n = len(x)
    if n < 4:
        return 0.0

    def _hsic(m1: np.ndarray, m2: np.ndarray) -> float:
        term1 = float((m1 * m2).sum())
        term2 = float(m1.sum() * m2.sum()) / ((n - 1) * (n - 2))
        term3 = 2.0 * float((m1.sum(axis=1) * m2.sum(axis=1)).sum()) / (n - 2)
        return (term1 + term2 - term3) / (n * (n - 3))

    hsic_xy = _hsic(k_mat, l_mat)
    hsic_xx = max(_hsic(k_mat, k_mat), 0.0)
    hsic_yy = max(_hsic(l_mat, l_mat), 0.0)
    denom = math.sqrt(hsic_xx * hsic_yy)
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(hsic_xy / denom, -1.0, 1.0))


def mutual_knn(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    x = _l2_normalize(np.asarray(a, dtype=np.float64))
    y = _l2_normalize(np.asarray(b, dtype=np.float64))
    n = len(x)
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        return 0.0
    sa = x @ x.T
    sb = y @ y.T
    np.fill_diagonal(sa, -np.inf)
    np.fill_diagonal(sb, -np.inf)
    na = np.argpartition(-sa, kth=k_eff - 1, axis=1)[:, :k_eff]
    nb = np.argpartition(-sb, kth=k_eff - 1, axis=1)[:, :k_eff]
    return float(np.mean([len(set(na[i].tolist()) & set(nb[i].tolist())) / k_eff for i in range(n)]))


def centered_trace_gram(x: np.ndarray) -> np.ndarray:
    xc = np.asarray(x, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    k = xc @ xc.T
    return k / max(float(np.trace(k)), 1e-12)


def compute_catch22_fft_features(
    signals: np.ndarray, *, require_pycatch22: bool = True
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute classical catch22 + spectral/morphological TS baseline from raw 512-pt signals."""
    try:
        import pycatch22
    except ImportError as exc:
        if require_pycatch22:
            raise ImportError(
                "pycatch22 is required for the mandatory catch22_fft PRH control."
            ) from exc
        pycatch22 = None

    feats = []
    for row in np.asarray(signals, dtype=np.float64):
        mu = float(row.mean())
        sd = float(row.std())
        xn = (row - mu) / max(sd, 1e-8)
        spec = np.abs(np.fft.rfft(xn)) ** 2
        bands = np.array_split(spec[1:], 16)
        band_feats = [math.log1p(float(b.mean())) for b in bands]
        ac = [float(np.dot(xn[:-lag], xn[lag:]) / len(xn)) for lag in (1, 2, 4, 8, 16, 32, 64)]
        thirds = np.array_split(xn, 3)
        morph = (
            [float(t.mean()) for t in thirds]
            + [float(t.std()) for t in thirds]
            + [float(xn.max()), float(xn.min()), float(np.argmax(np.abs(xn)) / len(xn))]
        )
        c22 = (
            [
                float(v) if math.isfinite(float(v)) else 0.0
                for v in pycatch22.catch22_all(xn.tolist())["values"]
            ]
            if pycatch22 is not None
            else []
        )
        feats.append(band_feats + ac + morph + c22)
    arr = np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    meta = {
        "pycatch22_installed": pycatch22 is not None,
        "feature_dim": int(arr.shape[1]),
    }
    return arr.astype(np.float32), meta


@torch.no_grad()
def compute_random_init_ts_features(signals: np.ndarray, seed: int = 74) -> np.ndarray:
    """Deterministic untrained 2-layer 1D-CNN + mean/max pool TS control on standardized 512-pt signal."""
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(1, 64, kernel_size=15, stride=4, padding=7),
        nn.GELU(),
        nn.Conv1d(64, 128, kernel_size=9, stride=4, padding=4),
        nn.GELU(),
    ).eval()
    x = torch.as_tensor(signals, dtype=torch.float32)
    x = (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True).clamp_min(1e-6)
    h = net(x.unsqueeze(1))
    return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1).numpy()


def standardize_fit_val(
    x_fit: np.ndarray, x_val: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    xf = np.asarray(x_fit, dtype=np.float64)
    xv = np.asarray(x_val, dtype=np.float64)
    mu = xf.mean(axis=0, keepdims=True)
    sd = xf.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return ((xf - mu) / sd).astype(np.float32), ((xv - mu) / sd).astype(np.float32)


def stratified_block_bootstrap(
    values: np.ndarray,
    blocks: np.ndarray,
    strata: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 74,
) -> dict[str, float]:
    """Stratified cluster bootstrap over blocks within each stratum (e.g., dev vs. heldout)."""
    vals = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    strata_blocks: list[np.ndarray] = []
    strata_weights: list[float] = []
    for st in np.unique(strata):
        mask = strata == st
        u_blks = np.unique(blocks[mask])
        b_means = np.asarray([vals[mask & (blocks == b)].mean() for b in u_blks], dtype=np.float64)
        strata_blocks.append(b_means)
        strata_weights.append(float(mask.sum()) / len(vals))

    samples = np.zeros(n_boot, dtype=np.float64)
    for b_means, w in zip(strata_blocks, strata_weights, strict=True):
        idx = rng.integers(0, len(b_means), size=(n_boot, len(b_means)))
        samples += w * b_means[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(vals.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def _evaluate_cross_modal_pair(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    y_fit: np.ndarray,
    y_val: np.ndarray,
    fit_groups: Sequence[str],
    val_scopes: list[str],
    *,
    standardize_side: str = "none",
) -> dict[str, Any]:
    """Evaluate BOTH centered common-rank Procrustes and centered CV Ridge for x -> y."""
    px_fit, px_val_in = (
        standardize_fit_val(x_fit, x_val) if standardize_side == "x" else (x_fit, x_val)
    )
    py_fit, py_val_in = (
        standardize_fit_val(y_fit, y_val) if standardize_side == "y" else (y_fit, y_val)
    )
    proc = fit_common_rank_procrustes(px_fit, py_fit)
    px_val, py_val = apply_common_rank_procrustes(px_val_in, py_val_in, proc)
    proc_cos = paired_recall(px_val, py_val, val_scopes, cosine=True, details=True)
    proc_csls = paired_recall(px_val, py_val, val_scopes, cosine=False, details=True)

    reg = fit_centered_cv_ridge(
        x_fit, y_fit, fit_groups, select_k=10, standardize_side=standardize_side
    )
    rx_val_c, _ = apply_centered_ridge(x_val, reg)
    y_val_arr = np.asarray(y_val, dtype=np.float64)
    if reg.get("z_mu_y") is not None and reg.get("z_sd_y") is not None:
        y_val_arr = (y_val_arr - reg["z_mu_y"]) / reg["z_sd_y"]
    ry_val_c = _l2_normalize(y_val_arr) - reg["mu_y"]
    reg_cos = paired_recall(rx_val_c, ry_val_c, val_scopes, cosine=True, details=True)
    reg_csls = paired_recall(rx_val_c, ry_val_c, val_scopes, cosine=False, details=True)

    return {
        "procrustes": {
            "retained_rank": proc["retained_rank"],
            "ls_scale": proc["ls_scale"],
            "cos_r1": float(proc_cos["r_at_1"]),
            "cos_r10": float(proc_cos["r_at_10"]),
            "csls_r10": float(proc_csls["r_at_10"]),
            "csls_r10_familiar": float(proc_csls["familiar"]["r_at_10"]),
            "csls_r10_novel": float(proc_csls["novel"]["r_at_10"]),
            "_csls_credit10": np.asarray(proc_csls["credit_at_10"], dtype=np.float64),
        },
        "ridge": {
            "alpha": reg["alpha"],
            "at_lower_bound": reg["at_lower_bound"],
            "at_upper_bound": reg["at_upper_bound"],
            "cos_r1": float(reg_cos["r_at_1"]),
            "cos_r10": float(reg_cos["r_at_10"]),
            "csls_r10": float(reg_csls["r_at_10"]),
            "csls_r10_familiar": float(reg_csls["familiar"]["r_at_10"]),
            "csls_r10_novel": float(reg_csls["novel"]["r_at_10"]),
            "_csls_credit10": np.asarray(reg_csls["credit_at_10"], dtype=np.float64),
        },
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def run_analyze(args: argparse.Namespace) -> None:
    """100% CPU Stage 1 audit: Info vs. Metric (H1a/H1b), PRH Transfer (H2), Head Removal (Q1)."""
    data_root = Path(args.dataset_v2)
    out_dir = Path(args.output)
    feat_dir = out_dir / "features"

    rows, arrays = load_dataset_no_test(data_root)
    val_rows = rows["val"][:32] if args.smoke else rows["val"]
    fit_rows = rows["fit"][:32] if args.smoke else rows["fit"]
    fit_n, val_n = len(fit_rows), len(val_rows)
    fit_groups = [r["facts"] for r in fit_rows]
    val_scopes = [r["scope"] for r in val_rows]
    val_blocks = np.asarray([r["block"] for r in val_rows], dtype=np.int64)
    if args.smoke:
        val_scopes = ["familiar" if i % 2 == 0 else "novel" for i in range(val_n)]
        val_blocks = np.asarray([i // 4 for i in range(val_n)], dtype=np.int64)
    val_strata = np.zeros(val_n, dtype=np.int64)

    dev_full = hard_gallery("dev")
    held_full = hard_gallery("heldout")
    verify_gallery_foils(dev_full)
    verify_gallery_foils(held_full)
    dev_gal = dev_full[:32] if args.smoke else dev_full
    held_gal = held_full[:32] if args.smoke else held_full
    dev_foils = [
        [f if f < len(dev_gal) else (i ^ 1) % len(dev_gal) for f in r["foils"]]
        for i, r in enumerate(dev_gal)
    ]
    held_foils = [
        [f if f < len(held_gal) else (i ^ 1) % len(held_gal) for f in r["foils"]]
        for i, r in enumerate(held_gal)
    ]
    dev_blocks = [r["block"] for r in dev_gal]
    held_blocks = [r["block"] for r in held_gal]
    two_gal_blocks = np.asarray(dev_blocks + held_blocks, dtype=np.int64)
    two_gal_strata = np.asarray([0] * len(dev_gal) + [1] * len(held_gal), dtype=np.int64)

    # Lexical TF-IDF control fitted strictly on SSL texts
    tfidf_vec = TfidfVectorizer(max_features=4096).fit(
        t for r in (rows["ssl"][:256] if args.smoke else rows["ssl"]) for t in r["views"]
    )

    def _tfidf_hard(gal: list[dict[str, Any]], foils: list[list[int]], blks: list[int]) -> dict[str, Any]:
        ta = tfidf_vec.transform([r["technical"] for r in gal]).toarray()
        tb = tfidf_vec.transform([r["plain"] for r in gal]).toarray()
        sim = _l2_normalize(ta) @ _l2_normalize(tb).T
        return _strip_private(score_hard_gallery_directional(sim, sim.T, foils, blks))

    lexical_controls = {
        "tfidf_hard_dev": _tfidf_hard(dev_gal, dev_foils, dev_blocks),
        "tfidf_hard_val": _tfidf_hard(held_gal, held_foils, held_blocks),
        "tfidf_val": paired_recall(
            tfidf_vec.transform([r["views"][0] for r in val_rows]).toarray(),
            tfidf_vec.transform([r["views"][1] for r in val_rows]).toarray(),
            val_scopes,
            cosine=True,
        ),
    }

    # TS anchors + mandatory PRH controls, ALL uniformly standardized on `fit`
    fit_sig, val_sig = arrays["fit_signal"][:fit_n], arrays["val_signal"][:val_n]
    c22_fit_raw, c22_meta = compute_catch22_fft_features(
        fit_sig, require_pycatch22=not args.smoke
    )
    c22_val_raw, _ = compute_catch22_fft_features(
        val_sig, require_pycatch22=not args.smoke
    )
    rnd_fit_raw = compute_random_init_ts_features(fit_sig)
    rnd_val_raw = compute_random_init_ts_features(val_sig)

    anchors = {
        "mantis": standardize_fit_val(arrays["fit_mantis"][:fit_n], arrays["val_mantis"][:val_n]),
        "fft": standardize_fit_val(arrays["fit_fft"][:fit_n], arrays["val_fft"][:val_n]),
        "catch22_fft": standardize_fit_val(c22_fit_raw, c22_val_raw),
        "random_init_ts": standardize_fit_val(rnd_fit_raw, rnd_val_raw),
    }
    perm_rng = np.random.default_rng(12345)
    perm_idx = perm_rng.permutation(val_n)

    if args.smoke:
        model_names = ["initial", "random", "74-identity_raw", "74-mlp_raw_768_2048_2048_256_LN_GELU"]
    else:
        model_names = ["initial", "random"] + [
            f"{seed}-{arm}" for seed in SEEDS for arm in ARMS
        ]

    per_model: dict[str, Any] = {}
    hard_row_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    prh_credit_cache: dict[str, dict[str, np.ndarray]] = {}
    gram_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    probe_seeds = (74,) if args.smoke else (74, 75, 76)

    for name in model_names:
        pt = torch.load(feat_dir / f"{name}.pt", map_location="cpu", weights_only=True)
        meta = pt.get("_meta")
        if not isinstance(meta, dict) or meta.get("smoke") != bool(args.smoke):
            raise RuntimeError(f"Feature file {name}.pt failed provenance/smoke validation.")

        ssl_all = np.concatenate([pt["ssl_0"].numpy(), pt["ssl_1"].numpy()], axis=0)
        fit_0, fit_1 = pt["fit_0"].numpy(), pt["fit_1"].numpy()
        fit_h0, fit_h1 = pt["fit_head_0"].numpy(), pt["fit_head_1"].numpy()
        val_0, val_1 = pt["val_0"].numpy(), pt["val_1"].numpy()
        val_l4_0, val_l8_0 = pt["val_l4_0"].numpy(), pt["val_l8_0"].numpy()
        val_h0, val_h1 = pt["val_head_0"].numpy(), pt["val_head_1"].numpy()
        dev_0, dev_1 = pt["hard_dev_0"].numpy(), pt["hard_dev_1"].numpy()
        dev_h0, dev_h1 = pt["hard_dev_head_0"].numpy(), pt["hard_dev_head_1"].numpy()
        held_0, held_1 = pt["hard_val_0"].numpy(), pt["hard_val_1"].numpy()
        held_h0, held_h1 = pt["hard_val_head_0"].numpy(), pt["hard_val_head_1"].numpy()

        # 1. Fit leak-free readout transforms
        mu_ssl = fit_center_only(ssl_all)
        zca_mu, zca_w, zca_shrink = fit_zca_ledoit_wolf(ssl_all)
        ridge_t2p = fit_centered_cv_ridge(fit_0, fit_1, fit_groups, select_k=1)
        ridge_p2t = fit_centered_cv_ridge(fit_1, fit_0, fit_groups, select_k=1)

        # Matched linear vs. nonlinear contrastive probes (averaged over probe_seeds)
        lin_probes = [
            fit_contrastive_probe(
                fit_0,
                fit_1,
                fit_groups,
                kind="linear",
                seed=ps,
                max_epochs=6 if args.smoke else 40,
            )
            for ps in probe_seeds
        ]
        mlp_probes = [
            fit_contrastive_probe(
                fit_0,
                fit_1,
                fit_groups,
                kind="mlp",
                seed=ps,
                max_epochs=6 if args.smoke else 40,
                hidden_dim=64 if args.smoke else 512,
            )
            for ps in probe_seeds
        ]

        def _cos_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            s = _l2_normalize(a) @ _l2_normalize(b).T
            return s, s.T

        def _ridge_sims(
            a: np.ndarray,
            b: np.ndarray,
            r_t2p: dict[str, Any] = ridge_t2p,
            r_p2t: dict[str, Any] = ridge_p2t,
        ) -> tuple[np.ndarray, np.ndarray]:
            pa_c, _ = apply_centered_ridge(a, r_t2p)
            pb_c, _ = apply_centered_ridge(b, r_p2t)
            tb_c = _l2_normalize(b) - r_t2p["mu_y"]
            ta_c = _l2_normalize(a) - r_p2t["mu_y"]
            return (
                _l2_normalize(pa_c) @ _l2_normalize(tb_c).T,
                _l2_normalize(pb_c) @ _l2_normalize(ta_c).T,
            )

        def _probe_sims(
            probes: list[tuple[nn.Module, nn.Module]], a: np.ndarray, b: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            s_fwd = np.mean(
                [_l2_normalize(apply_probe_net(p_t2p, a)) @ _l2_normalize(b).T for p_t2p, _ in probes],
                axis=0,
            )
            s_rev = np.mean(
                [_l2_normalize(apply_probe_net(p_p2t, b)) @ _l2_normalize(a).T for _, p_p2t in probes],
                axis=0,
            )
            return s_fwd, s_rev

        readout_sims: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
            "raw_cosine": {
                "dev": _cos_pair(dev_0, dev_1),
                "held": _cos_pair(held_0, held_1),
                "val": _cos_pair(val_0, val_1),
            },
            "head_kept_raw_cosine": {
                "dev": _cos_pair(dev_h0, dev_h1),
                "held": _cos_pair(held_h0, held_h1),
                "val": _cos_pair(val_h0, val_h1),
            },
            "center_only_ssl": {
                "dev": _cos_pair(apply_center_only(dev_0, mu_ssl), apply_center_only(dev_1, mu_ssl)),
                "held": _cos_pair(apply_center_only(held_0, mu_ssl), apply_center_only(held_1, mu_ssl)),
                "val": _cos_pair(apply_center_only(val_0, mu_ssl), apply_center_only(val_1, mu_ssl)),
            },
            "zca_lw_ssl": {
                "dev": _cos_pair(apply_zca(dev_0, zca_mu, zca_w), apply_zca(dev_1, zca_mu, zca_w)),
                "held": _cos_pair(apply_zca(held_0, zca_mu, zca_w), apply_zca(held_1, zca_mu, zca_w)),
                "val": _cos_pair(apply_zca(val_0, zca_mu, zca_w), apply_zca(val_1, zca_mu, zca_w)),
            },
            "linear_ridge_text": {
                "dev": _ridge_sims(dev_0, dev_1),
                "held": _ridge_sims(held_0, held_1),
                "val": _ridge_sims(val_0, val_1),
            },
            "linear_infonce_probe": {
                "dev": _probe_sims(lin_probes, dev_0, dev_1),
                "held": _probe_sims(lin_probes, held_0, held_1),
                "val": _probe_sims(lin_probes, val_0, val_1),
            },
            "nonlinear_mlp_probe": {
                "dev": _probe_sims(mlp_probes, dev_0, dev_1),
                "held": _probe_sims(mlp_probes, held_0, held_1),
                "val": _probe_sims(mlp_probes, val_0, val_1),
            },
        }

        info_vs_metric: dict[str, Any] = {
            "pair_budget": {
                "ssl_unsupervised_vectors_for_center_and_zca": int(len(ssl_all)),
                "text_text_fit_pairs_for_probes": fit_n,
                "probe_seeds": list(probe_seeds),
            },
            "zca_lw_shrinkage": zca_shrink,
            "ridge_t2p": {
                "alpha": ridge_t2p["alpha"],
                "at_lower_bound": ridge_t2p["at_lower_bound"],
                "at_upper_bound": ridge_t2p["at_upper_bound"],
            },
            "ridge_p2t": {
                "alpha": ridge_p2t["alpha"],
                "at_lower_bound": ridge_p2t["at_lower_bound"],
                "at_upper_bound": ridge_p2t["at_upper_bound"],
            },
            "modes": {},
        }
        hard_row_cache[name] = {}

        for mname, splits in readout_sims.items():
            s_dev = score_hard_gallery_directional(*splits["dev"], dev_foils, dev_blocks)
            s_held = score_hard_gallery_directional(*splits["held"], held_foils, held_blocks)
            s_val_foil = score_val_one_factor_foils(*splits["val"], val_rows)

            # Full 1024 val retrieval (forward t->p) with familiar/novel breakdown
            v_sim = splits["val"][0]
            diag = np.diag(v_sim)[:, None]
            higher = (v_sim > diag).sum(axis=1)
            ties = (v_sim == diag).sum(axis=1)
            c1 = np.clip((1.0 - higher) / ties, 0.0, 1.0)
            c10 = np.clip((10.0 - higher) / ties, 0.0, 1.0)
            sc_arr = np.asarray(val_scopes)

            hard_row_cache[name][mname] = {
                "dev_r1": s_dev["_per_row_r1"],
                "held_r1": s_held["_per_row_r1"],
                "two_gal_r1": np.concatenate([s_dev["_per_row_r1"], s_held["_per_row_r1"]]),
                "two_gal_foil": np.concatenate([s_dev["_per_row_foil"], s_held["_per_row_foil"]]),
                "val_r1": c1,
                "val_r1_novel_mask": (sc_arr == "novel"),
            }
            info_vs_metric["modes"][mname] = {
                "hard_dev": _strip_private(s_dev),
                "hard_val": _strip_private(s_held),
                "two_gallery_mean_r1": float(hard_row_cache[name][mname]["two_gal_r1"].mean()),
                "two_gallery_mean_foil": float(hard_row_cache[name][mname]["two_gal_foil"].mean()),
                "val_r1_all": float(c1.mean()),
                "val_r1_familiar": float(c1[sc_arr == "familiar"].mean()),
                "val_r1_novel": float(c1[sc_arr == "novel"].mean()),
                "val_r10_all": float(c10.mean()),
                "val_r10_familiar": float(c10[sc_arr == "familiar"].mean()),
                "val_r10_novel": float(c10[sc_arr == "novel"].mean()),
                "val_1f": s_val_foil,
            }

        # 2. PRH Transfer & Head-Kept vs. Head-Removed (strictly 0 neural TS-text pairs)
        prh: dict[str, Any] = {
            "pair_budget": {
                "neural_ts_text_pairs": 0,
                "align_fit_and_cv_pairs": fit_n,
                "val_eval_pairs": val_n,
                "calib_pairs": 0,
                "test_pairs": 0,
            },
            "encoder_geometry_val": compute_rankme_and_pr(val_0),
            "head_geometry_val": compute_rankme_and_pr(val_h0),
            "layer_sweep_val_mantis_intrinsic": {
                f"L{l_idx}": {
                    "ucka": unbiased_cka(arr, anchors["mantis"][1]),
                    "mnn10": mutual_knn(arr, anchors["mantis"][1], k=10),
                }
                for l_idx, arr in ((4, val_l4_0), (8, val_l8_0), (12, val_0))
            },
            "anchors": {},
        }
        kh = centered_trace_gram(val_0)
        kz = centered_trace_gram(val_h0)
        gram_cache[name] = (kh, kz)
        prh["head_gram_distortion_frob"] = float(np.linalg.norm(kh - kz, "fro"))
        prh["head_vs_encoder_ucka"] = unbiased_cka(val_0, val_h0)
        prh_credit_cache[name] = {}

        for aname, (y_fit, y_val) in anchors.items():
            # Intrinsic (0 alignment pairs) + permutation null
            ucka_h = unbiased_cka(val_0, y_val)
            mnn_h = mutual_knn(val_0, y_val, k=10)
            ucka_z = unbiased_cka(val_h0, y_val)
            mnn_z = mutual_knn(val_h0, y_val, k=10)
            ucka_null = unbiased_cka(val_0, y_val[perm_idx])
            mnn_null = mutual_knn(val_0, y_val[perm_idx], k=10)

            # Technical text -> TS (encoder H)
            t2ts_h = _evaluate_cross_modal_pair(fit_0, val_0, y_fit, y_val, fit_groups, val_scopes)
            # Plain text -> TS (encoder H)
            p2ts_h = _evaluate_cross_modal_pair(fit_1, val_1, y_fit, y_val, fit_groups, val_scopes)
            # TS -> Technical text (encoder H, decoder-side direction!)
            ts2t_h = _evaluate_cross_modal_pair(y_fit, y_val, fit_0, val_0, fit_groups, val_scopes)
            # Technical text -> TS (head-kept Z, answering Question 1!)
            t2ts_z = _evaluate_cross_modal_pair(fit_h0, val_h0, y_fit, y_val, fit_groups, val_scopes)
            # Plain text -> TS (head-kept Z)
            p2ts_z = _evaluate_cross_modal_pair(fit_h1, val_h1, y_fit, y_val, fit_groups, val_scopes)

            if aname == "mantis":
                prh_credit_cache[name] = {
                    "tech_proc_csls10": t2ts_h["procrustes"]["_csls_credit10"],
                    "tech_ridge_csls10": t2ts_h["ridge"]["_csls_credit10"],
                    "plain_proc_csls10": p2ts_h["procrustes"]["_csls_credit10"],
                    "plain_ridge_csls10": p2ts_h["ridge"]["_csls_credit10"],
                    "ts2tech_proc_csls10": ts2t_h["procrustes"]["_csls_credit10"],
                    "ts2tech_ridge_csls10": ts2t_h["ridge"]["_csls_credit10"],
                    "head_tech_ridge_csls10": t2ts_z["ridge"]["_csls_credit10"],
                    "head_plain_ridge_csls10": p2ts_z["ridge"]["_csls_credit10"],
                }

            prh["anchors"][aname] = {
                "intrinsic_encoder_ucka": ucka_h,
                "intrinsic_encoder_mnn10": mnn_h,
                "intrinsic_head_ucka": ucka_z,
                "intrinsic_head_mnn10": mnn_z,
                "intrinsic_perm_null_ucka": ucka_null,
                "intrinsic_perm_null_mnn10": mnn_null,
                "encoder_tech_to_ts": _strip_private(t2ts_h),
                "encoder_plain_to_ts": _strip_private(p2ts_h),
                "encoder_ts_to_tech": _strip_private(ts2t_h),
                "head_tech_to_ts": _strip_private(t2ts_z),
                "head_plain_to_ts": _strip_private(p2ts_z),
            }

        per_model[name] = {"info_vs_metric": info_vs_metric, "prh": prh}
        print(
            f"[analyze] {name}: raw={info_vs_metric['modes']['raw_cosine']['two_gallery_mean_r1']:.4f} "
            f"ctr={info_vs_metric['modes']['center_only_ssl']['two_gallery_mean_r1']:.4f} "
            f"zca={info_vs_metric['modes']['zca_lw_ssl']['two_gallery_mean_r1']:.4f} "
            f"ridge={info_vs_metric['modes']['linear_ridge_text']['two_gallery_mean_r1']:.4f} "
            f"linNCE={info_vs_metric['modes']['linear_infonce_probe']['two_gallery_mean_r1']:.4f} "
            f"mlpNCE={info_vs_metric['modes']['nonlinear_mlp_probe']['two_gallery_mean_r1']:.4f} "
            f"headRaw={info_vs_metric['modes']['head_kept_raw_cosine']['two_gallery_mean_r1']:.4f} | "
            f"mantis_proc={prh['anchors']['mantis']['encoder_tech_to_ts']['procrustes']['csls_r10']:.4f} "
            f"mantis_ridge={prh['anchors']['mantis']['encoder_tech_to_ts']['ridge']['csls_r10']:.4f}",
            flush=True,
        )

    # Aggregate by arm + PR #26 cross-seed diagnostic + stratified block-bootstrap contrasts
    arm_summary: dict[str, Any] = {}
    arms_present = ["identity_raw", "mlp_raw_768_2048_2048_256_LN_GELU"] if args.smoke else list(ARMS)
    seeds_present = (74,) if args.smoke else SEEDS

    all_modes = (
        "raw_cosine",
        "head_kept_raw_cosine",
        "center_only_ssl",
        "zca_lw_ssl",
        "linear_ridge_text",
        "linear_infonce_probe",
        "nonlinear_mlp_probe",
    )
    for arm in arms_present:
        seed_names = [f"{s}-{arm}" for s in seeds_present if f"{s}-{arm}" in per_model]
        if not seed_names:
            continue
        arm_entry: dict[str, Any] = {"seeds": list(seeds_present), "modes": {}, "prh": {}}
        for mname in all_modes:
            arm_entry["modes"][mname] = {
                "two_gallery_mean_r1": float(
                    np.mean([per_model[n]["info_vs_metric"]["modes"][mname]["two_gallery_mean_r1"] for n in seed_names])
                ),
                "hard_val_r1": float(
                    np.mean([per_model[n]["info_vs_metric"]["modes"][mname]["hard_val"]["r_at_1"] for n in seed_names])
                ),
                "two_gallery_mean_foil": float(
                    np.mean([per_model[n]["info_vs_metric"]["modes"][mname]["two_gallery_mean_foil"] for n in seed_names])
                ),
                "val_r1_novel": float(
                    np.mean([per_model[n]["info_vs_metric"]["modes"][mname]["val_r1_novel"] for n in seed_names])
                ),
                "val_r10_all": float(
                    np.mean([per_model[n]["info_vs_metric"]["modes"][mname]["val_r10_all"] for n in seed_names])
                ),
            }
        # PR #26 Transfer.lean cross-seed diagnostic (numerical sanity check + distortion magnitude)
        dk_h_list, dk_z_list, dr_list, slack_list = [], [], [], []
        for i in range(len(seed_names)):
            for j in range(i + 1, len(seed_names)):
                kh1, kz1 = gram_cache[seed_names[i]]
                kh2, kz2 = gram_cache[seed_names[j]]
                dk_h = float(np.linalg.norm(kh1 - kh2, "fro"))
                dk_z = float(np.linalg.norm(kz1 - kz2, "fro"))
                dr = float(np.linalg.norm((kh1 - kz1) - (kh2 - kz2), "fro"))
                dk_h_list.append(dk_h)
                dk_z_list.append(dk_z)
                dr_list.append(dr)
                slack_list.append(dk_z - abs(dk_h - dr))
        arm_entry["prh"]["transfer_cross_seed_diagnostic"] = {
            "mean_dK_H": float(np.mean(dk_h_list)) if dk_h_list else 0.0,
            "mean_dK_Z": float(np.mean(dk_z_list)) if dk_z_list else 0.0,
            "mean_dR": float(np.mean(dr_list)) if dr_list else 0.0,
            "min_triangle_ineq_slack": float(np.min(slack_list)) if slack_list else 0.0,
        }
        arm_entry["prh"]["encoder_rankme"] = float(
            np.mean([per_model[n]["prh"]["encoder_geometry_val"]["rankme"] for n in seed_names])
        )
        arm_entry["prh"]["head_rankme"] = float(
            np.mean([per_model[n]["prh"]["head_geometry_val"]["rankme"] for n in seed_names])
        )
        arm_entry["prh"]["head_distortion_frob"] = float(
            np.mean([per_model[n]["prh"]["head_gram_distortion_frob"] for n in seed_names])
        )
        for aname in anchors:
            arm_entry["prh"][aname] = {
                "intrinsic_encoder_ucka": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["intrinsic_encoder_ucka"] for n in seed_names])
                ),
                "intrinsic_encoder_mnn10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["intrinsic_encoder_mnn10"] for n in seed_names])
                ),
                "encoder_tech_proc_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["encoder_tech_to_ts"]["procrustes"]["csls_r10"] for n in seed_names])
                ),
                "encoder_tech_ridge_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["encoder_tech_to_ts"]["ridge"]["csls_r10"] for n in seed_names])
                ),
                "encoder_plain_proc_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["encoder_plain_to_ts"]["procrustes"]["csls_r10"] for n in seed_names])
                ),
                "encoder_plain_ridge_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["encoder_plain_to_ts"]["ridge"]["csls_r10"] for n in seed_names])
                ),
                "encoder_ts2tech_ridge_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["encoder_ts_to_tech"]["ridge"]["csls_r10"] for n in seed_names])
                ),
                "head_tech_ridge_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["head_tech_to_ts"]["ridge"]["csls_r10"] for n in seed_names])
                ),
                "head_plain_ridge_csls10": float(
                    np.mean([per_model[n]["prh"]["anchors"][aname]["head_plain_to_ts"]["ridge"]["csls_r10"] for n in seed_names])
                ),
            }
        arm_summary[arm] = arm_entry

    # Paired stratified block-bootstrap contrasts (H1a, H1b, H2, Q1 head-removal)
    contrasts_text: dict[str, Any] = {}
    contrasts_prh: dict[str, Any] = {}
    contrast_pairs = (
        [("mlp_raw_768_2048_2048_256_LN_GELU", "identity_raw")]
        if args.smoke
        else [
            ("mlp_raw_768_2048_2048_256_LN_GELU", "haar_rank_G"),
            ("mlp_raw_768_2048_2048_256_LN_GELU", "haar_rank_static"),
            ("mlp_raw_768_2048_2048_256_LN_GELU", "identity_raw"),
            ("haar_rank_G", "identity_raw"),
            ("fixed_G", "haar_rank_G"),
        ]
    )

    for arm_a, arm_b in contrast_pairs:
        key = f"{arm_a}__minus__{arm_b}"
        a_raw = np.mean([hard_row_cache[f"{s}-{arm_a}"]["raw_cosine"]["two_gal_r1"] for s in seeds_present], axis=0)
        b_raw = np.mean([hard_row_cache[f"{s}-{arm_b}"]["raw_cosine"]["two_gal_r1"] for s in seeds_present], axis=0)
        raw_diff = a_raw - b_raw

        entry: dict[str, Any] = {
            "conditioned_on": "fixed trained checkpoints and fixed two-gallery benchmark (stratified 8+8 blocks)",
            "modes": {},
        }
        for mname in all_modes:
            a_m = np.mean([hard_row_cache[f"{s}-{arm_a}"][mname]["two_gal_r1"] for s in seeds_present], axis=0)
            b_m = np.mean([hard_row_cache[f"{s}-{arm_b}"][mname]["two_gal_r1"] for s in seeds_present], axis=0)
            diff_m = a_m - b_m
            # Joint test statistic for H1a/H1b: T = delta_mode - 0.5 * delta_raw (< 0 => >= 50% closure)
            t_closure = diff_m - 0.5 * raw_diff
            # Constructive recovery: how much comparator b gained toward raw a, minus 0.5 * raw gap
            t_constructive = (b_m - b_raw) - 0.5 * raw_diff
            # Safety check: did conditioning degrade arm a?
            a_degradation = a_m - a_raw
            per_seed_diffs = [
                float(
                    (
                        hard_row_cache[f"{s}-{arm_a}"][mname]["two_gal_r1"]
                        - hard_row_cache[f"{s}-{arm_b}"][mname]["two_gal_r1"]
                    ).mean()
                )
                for s in seeds_present
            ]
            val_a_raw = np.mean([hard_row_cache[f"{s}-{arm_a}"]["raw_cosine"]["val_r1"] for s in seeds_present], axis=0)
            val_b_raw = np.mean([hard_row_cache[f"{s}-{arm_b}"]["raw_cosine"]["val_r1"] for s in seeds_present], axis=0)
            val_a_m = np.mean([hard_row_cache[f"{s}-{arm_a}"][mname]["val_r1"] for s in seeds_present], axis=0)
            val_b_m = np.mean([hard_row_cache[f"{s}-{arm_b}"][mname]["val_r1"] for s in seeds_present], axis=0)
            val_raw_diff = val_a_raw - val_b_raw
            val_diff_m = val_a_m - val_b_m
            nov_mask = hard_row_cache[f"{seeds_present[0]}-{arm_a}"][mname]["val_r1_novel_mask"]
            entry["modes"][mname] = {
                "diff_r1": stratified_block_bootstrap(diff_m, two_gal_blocks, two_gal_strata),
                "per_seed_diff_r1": per_seed_diffs,
                "t_closure_minus_half_raw": stratified_block_bootstrap(
                    t_closure, two_gal_blocks, two_gal_strata
                ),
                "t_constructive_recovery_minus_half_raw": stratified_block_bootstrap(
                    t_constructive, two_gal_blocks, two_gal_strata
                ),
                "arm_a_change_vs_raw": stratified_block_bootstrap(
                    a_degradation, two_gal_blocks, two_gal_strata
                ),
                "val_r1_diff": stratified_block_bootstrap(val_diff_m, val_blocks, val_strata),
                "val_r1_t_closure": stratified_block_bootstrap(
                    val_diff_m - 0.5 * val_raw_diff, val_blocks, val_strata
                ),
                "val_r1_t_constructive": stratified_block_bootstrap(
                    (val_b_m - val_b_raw) - 0.5 * val_raw_diff, val_blocks, val_strata
                ),
                "val_r1_arm_a_change": stratified_block_bootstrap(
                    val_a_m - val_a_raw, val_blocks, val_strata
                ),
                "val_r1_novel_diff": stratified_block_bootstrap(
                    val_diff_m[nov_mask], val_blocks[nov_mask], val_strata[nov_mask]
                ),
                "val_r1_novel_t_closure": stratified_block_bootstrap(
                    (val_diff_m - 0.5 * val_raw_diff)[nov_mask],
                    val_blocks[nov_mask],
                    val_strata[nov_mask],
                ),
                "val_r1_novel_t_constructive": stratified_block_bootstrap(
                    ((val_b_m - val_b_raw) - 0.5 * val_raw_diff)[nov_mask],
                    val_blocks[nov_mask],
                    val_strata[nov_mask],
                ),
            }
        contrasts_text[key] = entry

        # H2 PRH contrasts on Dataset v2 val (256 blocks)
        prh_entry: dict[str, Any] = {
            "conditioned_on": "fixed trained checkpoints and Dataset v2 val (256 matched blocks)",
            "mantis": {},
        }
        for metric_k in (
            "tech_proc_csls10",
            "tech_ridge_csls10",
            "plain_proc_csls10",
            "plain_ridge_csls10",
            "ts2tech_proc_csls10",
            "ts2tech_ridge_csls10",
        ):
            a_c = np.mean([prh_credit_cache[f"{s}-{arm_a}"][metric_k] for s in seeds_present], axis=0)
            b_c = np.mean([prh_credit_cache[f"{s}-{arm_b}"][metric_k] for s in seeds_present], axis=0)
            per_seed_c = [
                float((prh_credit_cache[f"{s}-{arm_a}"][metric_k] - prh_credit_cache[f"{s}-{arm_b}"][metric_k]).mean())
                for s in seeds_present
            ]
            prh_entry["mantis"][metric_k] = {
                **stratified_block_bootstrap(a_c - b_c, val_blocks, val_strata),
                "per_seed_diff": per_seed_c,
            }
        contrasts_prh[key] = prh_entry

    # Head-removal contrast (Q1: Encoder H minus Head-Kept Z) per arm on hard galleries & Mantis
    head_removal_contrasts: dict[str, Any] = {}
    for arm in arms_present:
        h_r1 = np.mean([hard_row_cache[f"{s}-{arm}"]["raw_cosine"]["two_gal_r1"] for s in seeds_present], axis=0)
        z_r1 = np.mean([hard_row_cache[f"{s}-{arm}"]["head_kept_raw_cosine"]["two_gal_r1"] for s in seeds_present], axis=0)
        h_m = np.mean([prh_credit_cache[f"{s}-{arm}"]["tech_ridge_csls10"] for s in seeds_present], axis=0)
        z_m = np.mean([prh_credit_cache[f"{s}-{arm}"]["head_tech_ridge_csls10"] for s in seeds_present], axis=0)
        head_removal_contrasts[arm] = {
            "text_two_gal_H_minus_Z_r1": stratified_block_bootstrap(
                h_r1 - z_r1, two_gal_blocks, two_gal_strata
            ),
            "mantis_tech_ridge_H_minus_Z_csls10": stratified_block_bootstrap(
                h_m - z_m, val_blocks, val_strata
            ),
        }

    report = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "smoke": bool(args.smoke),
        "catch22_meta": c22_meta,
        "lexical_controls": lexical_controls,
        "baselines": {k: per_model[k] for k in ("initial", "random") if k in per_model},
        "arm_summary": arm_summary,
        "contrasts_text": contrasts_text,
        "contrasts_prh": contrasts_prh,
        "head_removal_contrasts": head_removal_contrasts,
        "per_model": per_model,
    }
    _atomic_write_json(out_dir / "stage1_audit.json", report)
    print(f"[analyze] Wrote {out_dir / 'stage1_audit.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 projector audit (0 SSL backbone training).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("extract", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-v2", required=True)
        p.add_argument("--source-run", default=".")
        p.add_argument("--output", required=True)
        p.add_argument("--ssl-fit-size", type=int, default=2048)
        p.add_argument("--min-free-gib", type=float, default=5.0)
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--smoke", action="store_true")

    args = parser.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    else:
        run_analyze(args)


if __name__ == "__main__":
    main()

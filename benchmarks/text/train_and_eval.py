"""Training and dual evaluation runner (pure-text + frozen-anchor cross-modal) for Text SSL."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from losses import build_loss

from benchmarks.common.runtime import (
    assert_no_grad_accum_trap,
    collect_environment_metadata,
    seed_everything,
)

from .evaluate import evaluate_crossmodal_r10, evaluate_pure_text
from .model import (
    HistoricalHalfRangeSIGRegLoss,
    TextJEPAEncoder,
    TextModelConfig,
    build_text_encoder,
)


def _load_multiview_jsonl_or_parquet(path: Path) -> list[dict[str, Any]]:
    """Load multi-view text corpus rows ({'views': [str, ...]}) from JSONL or Parquet."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _make_synthetic_smoke_corpus(n_items: int = 64, n_views: int = 4, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic multi-view text smoke corpus requiring zero downloads."""
    rng = np.random.default_rng(seed)
    trends = ["rising", "falling", "flat", "oscillating"]
    regimes = ["calm", "bursty", "drifting", "periodic"]
    rows = []
    for i in range(n_items):
        tr = trends[i % len(trends)]
        rg = regimes[(i // len(trends)) % len(regimes)]
        views = [
            f"signal {i % 17} exhibits {tr} {rg} behavior with shift {int(rng.integers(0, 9))}"
            for _ in range(n_views)
        ]
        rows.append({"id": f"smoke_{i:04d}", "views": views, "trend": tr, "regime": rg})
    return rows


def _simple_hash_tokenize(
    texts: list[str], *, vocab_size: int = 256, max_length: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic whitespace hash tokenizer for zero-download CPU smoke mode."""
    bsz = len(texts)
    ids = torch.zeros((bsz, max_length), dtype=torch.long)
    mask = torch.zeros((bsz, max_length), dtype=torch.long)
    for i, t in enumerate(texts):
        toks = t.lower().split()[:max_length]
        for j, tok in enumerate(toks):
            ids[i, j] = 1 + (sum(ord(c) * (k + 1) for k, c in enumerate(tok)) % (vocab_size - 1))
            mask[i, j] = 1
    return ids, mask


@torch.no_grad()
def _encode_texts(
    encoder: TextJEPAEncoder,
    texts: list[str],
    *,
    tokenizer: Any | None,
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 128,
    use_bf16: bool = False,
) -> np.ndarray:
    encoder.eval()
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    out: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        if tokenizer is None:
            input_ids, attn_mask = _simple_hash_tokenize(
                chunk, vocab_size=encoder.cfg.vocab_size, max_length=max_length
            )
        else:
            tok = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids, attn_mask = tok["input_ids"], tok["attention_mask"]
        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            emb = encoder.encode_backbone(input_ids, attn_mask)
        out.append(emb.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def run_text_benchmark(
    *,
    loss_name: str = "mmse_lw",
    loss_kwargs: dict[str, Any] | None = None,
    model_mode: str = "warm_base",  # "warm_base" | "scratch_small"
    proj_norm: str = "layer",
    proj_out_dim: int = 256,
    steps: int = 1000,
    batch_size: int = 128,
    n_views: int = 8,
    lr: float = 1e-3,
    backbone_lr: float | None = None,
    weight_decay: float = 1e-2,
    seed: int = 42,
    corpus_path: str | Path | None = None,
    anchor_npz_path: str | Path | None = None,
    grad_accum_steps: int = 1,
    allow_grad_accum_mismatch: bool = False,
    activation_checkpointing: bool = False,
    use_bf16: bool = True,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run Multi-View Text SSL training with step-0/BoW controls, pure-text eval, and optional cross-modal R@10."""
    assert_no_grad_accum_trap(grad_accum_steps, allow_mismatch=allow_grad_accum_mismatch)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    if smoke:
        n_views = min(n_views, 4)
        batch_size = min(batch_size, 16)
        steps = min(steps, 10)
        proj_out_dim = min(proj_out_dim, 64)
        cfg = TextModelConfig(
            mode="micro_smoke",
            proj_hidden_dim=128,
            proj_out_dim=proj_out_dim,
            proj_norm=proj_norm,
            vocab_size=256,
            max_length=32,
            activation_checkpointing=activation_checkpointing,
        )
        rows = _make_synthetic_smoke_corpus(n_items=64, n_views=n_views, seed=seed)
        eval_rows = _make_synthetic_smoke_corpus(n_items=32, n_views=2, seed=seed + 99)
        tokenizer = None
    else:
        if corpus_path is None:
            raise ValueError(
                "corpus_path is required for non-smoke Text runs (fetch via benchmarks/manifests/text.json)."
            )
        from transformers import AutoTokenizer

        cfg = TextModelConfig(
            mode=model_mode,
            proj_out_dim=proj_out_dim,
            proj_norm=proj_norm,
            activation_checkpointing=activation_checkpointing,
        )
        tokenizer = AutoTokenizer.from_pretrained(cfg.init_from)
        all_rows = _load_multiview_jsonl_or_parquet(Path(corpus_path))
        # Hold out last 512 rows for pure-text evaluation when separate eval file is not passed
        eval_rows = all_rows[-512:]
        rows = all_rows[:-512]

    encoder = build_text_encoder(cfg).to(device)
    eval_a = [r["views"][0] for r in eval_rows]
    eval_b = [r["views"][1] for r in eval_rows]

    out: dict[str, Any] = {
        "suite": "text",
        "loss_name": loss_name,
        "loss_kwargs": dict(loss_kwargs or {}),
        "model_mode": cfg.mode,
        "proj_norm": proj_norm,
        "proj_out_dim": int(proj_out_dim),
        "batch_size": int(batch_size),
        "steps": int(steps),
        "seed": int(seed),
        "smoke": bool(smoke),
        "env": collect_environment_metadata(use_bf16=amp_enabled),
    }

    # Mandatory step-0 / untrained baseline before SSL updates
    step0_a = _encode_texts(
        encoder, eval_a, tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
    )
    step0_b = _encode_texts(
        encoder, eval_b, tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
    )
    out["baseline_step0"] = evaluate_pure_text(step0_a, step0_b, texts_a=eval_a, texts_b=eval_b)

    if loss_name == "step0":
        return out

    if loss_name == "historical_sigreg_half_range":
        criterion: torch.nn.Module = HistoricalHalfRangeSIGRegLoss(**(loss_kwargs or {})).to(device)
    else:
        criterion = build_loss(loss_name, **(loss_kwargs or {})).to(device)

    bb_lr = float(backbone_lr) if backbone_lr is not None else (5e-5 if cfg.mode == "warm_base" else lr)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder.backbone.parameters(), "lr": bb_lr, "weight_decay": weight_decay},
            {"params": encoder.projector.parameters(), "lr": lr, "weight_decay": weight_decay},
        ]
    )

    rng = np.random.default_rng(seed + 1000)
    n_train = len(rows)
    clipped = 0
    last_loss = 0.0
    encoder.train()

    for step in range(1, steps + 1):
        warmup = max(1, int(0.05 * steps))
        scale = (
            step / warmup
            if step <= warmup
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        )
        optimizer.param_groups[0]["lr"] = bb_lr * scale
        optimizer.param_groups[1]["lr"] = lr * scale

        idx = rng.integers(0, n_train, size=batch_size)
        flat_texts: list[str] = []
        for v in range(n_views):
            for i in idx:
                v_list = rows[int(i)]["views"]
                flat_texts.append(v_list[v % len(v_list)])

        if tokenizer is None:
            input_ids, attn_mask = _simple_hash_tokenize(
                flat_texts, vocab_size=cfg.vocab_size, max_length=cfg.max_length
            )
        else:
            tok = tokenizer(
                flat_texts,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            )
            input_ids, attn_mask = tok["input_ids"], tok["attention_mask"]

        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _, proj = encoder(input_ids, attn_mask)
        views = proj.view(n_views, batch_size, cfg.proj_out_dim)
        loss = criterion(views)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0))
        if gn > 1.0:
            clipped += 1
        optimizer.step()
        last_loss = float(loss.detach().cpu().item())

    out["training"] = {
        "final_loss": last_loss,
        "clip_rate": clipped / max(1, steps),
    }

    emb_a = _encode_texts(
        encoder, eval_a, tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
    )
    emb_b = _encode_texts(
        encoder, eval_b, tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
    )
    out["pure_text_eval"] = evaluate_pure_text(emb_a, emb_b)

    if anchor_npz_path is not None:
        anc = np.load(anchor_npz_path, allow_pickle=False)
        out["crossmodal_eval"] = evaluate_crossmodal_r10(
            text_fit=_encode_texts(
                encoder, anc["fit_texts"].tolist(), tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
            ),
            anchor_fit=anc["fit_anchors"],
            text_val=_encode_texts(
                encoder, anc["val_texts"].tolist(), tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
            ),
            anchor_val=anc["val_anchors"],
            text_test=_encode_texts(
                encoder, anc["test_texts"].tolist(), tokenizer=tokenizer, device=device, max_length=cfg.max_length, use_bf16=amp_enabled
            ),
            anchor_test=anc["test_anchors"],
        )

    return out

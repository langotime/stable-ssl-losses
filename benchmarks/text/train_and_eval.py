"""Training and dual evaluation runner (pure-text + frozen-anchor cross-modal) for Text SSL."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.common.runtime import (
    assert_no_grad_accum_trap,
    collect_environment_metadata,
    seed_everything,
)
from losses import build_loss

from .evaluate import evaluate_crossmodal_r10, evaluate_pure_text
from .model import (
    FullWristbandRefLoss,
    HistoricalHalfRangeSIGRegLoss,
    TextJEPAEncoder,
    TextModelConfig,
    build_text_encoder,
    save_text_encoder_safetensors,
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


def _sample_cropped_token_views(
    tokenized_items: list[list[list[int]]],
    item_indices: np.ndarray,
    *,
    n_views: int,
    n_global: int,
    gscale: tuple[float, float],
    lscale: tuple[float, float],
    mask_ratio: float,
    cls_id: int,
    sep_id: int,
    mask_id: int,
    pad_id: int,
    max_length: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample distinct multi-view span crops + [MASK] corruption into [V*B, L] token tensors."""
    bsz = int(len(item_indices))
    rows_ids: list[list[int]] = []
    max_seq = 2

    # Pre-select distinct view order per item
    orders = [rng.permutation(len(tokenized_items[int(i)])).tolist() for i in item_indices]
    for v in range(n_views):
        lo, hi = gscale if v < n_global else lscale
        for b_idx, item_idx in enumerate(item_indices):
            pool = tokenized_items[int(item_idx)]
            seq = pool[orders[b_idx][v % len(pool)]][: max_length - 2]
            if seq:
                frac = lo if hi <= lo else float(rng.uniform(lo, hi))
                keep = max(1, min(len(seq), int(round(len(seq) * frac))))
                start = int(rng.integers(0, len(seq) - keep + 1)) if keep < len(seq) else 0
                cropped = list(seq[start : start + keep])
                if mask_ratio > 0.0:
                    flags = rng.random(keep) < mask_ratio
                    for k_i, fl in enumerate(flags):
                        if fl:
                            cropped[k_i] = mask_id
                seq = cropped
            framed = [cls_id, *seq, sep_id]
            if len(framed) > max_seq:
                max_seq = len(framed)
            rows_ids.append(framed)

    out_ids = torch.full((n_views * bsz, max_seq), pad_id, dtype=torch.long)
    out_mask = torch.zeros((n_views * bsz, max_seq), dtype=torch.long)
    for row_i, seq in enumerate(rows_ids):
        ln = len(seq)
        out_ids[row_i, :ln] = torch.tensor(seq, dtype=torch.long)
        out_mask[row_i, :ln] = 1
    return out_ids, out_mask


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
    proj_hidden_dim: int = 2048,
    proj_out_dim: int = 256,
    proj_layers: int = 3,
    has_projector: bool = True,
    pooling: str = "cls",
    steps: int = 1000,
    batch_size: int = 128,
    n_views: int = 8,
    n_global_views: int = 2,
    gscale: tuple[float, float] = (0.5, 1.0),
    lscale: tuple[float, float] = (0.15, 0.5),
    mask_ratio: float = 0.15,
    lr: float | None = None,
    backbone_lr: float | None = None,
    warmup_frac: float | None = None,
    weight_decay: float | None = None,
    seed: int = 42,
    text_dataset: str | Path | None = None,
    text_dataset_test: bool = False,
    offline: bool = False,
    corpus_path: str | Path | None = None,
    anchor_npz_path: str | Path | None = None,
    save_checkpoint_dir: str | Path | None = None,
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

    if text_dataset_test and text_dataset is None:
        raise ValueError("text_dataset_test requires text_dataset")
    if text_dataset is not None:
        if smoke or corpus_path is not None or anchor_npz_path is not None:
            raise ValueError("Pinned text dataset requires isolated inputs")
        from .dataset import MANIFEST_SHA256, load_dataset
        from .paired import controls, evaluate

        groups, anchors = load_dataset(Path(text_dataset))
    tokenized_train: list[list[list[int]]] | None = None
    if smoke:
        n_views = min(n_views, 4)
        batch_size = min(batch_size, 16)
        steps = min(steps, 10)
        proj_out_dim = min(proj_out_dim, 64)
        cfg = TextModelConfig(
            mode="micro_smoke",
            proj_hidden_dim=128,
            proj_out_dim=proj_out_dim,
            proj_layers=proj_layers,
            proj_norm=proj_norm,
            pooling=pooling,
            vocab_size=256,
            max_length=32,
            activation_checkpointing=activation_checkpointing,
            has_projector=has_projector,
        )
        rows = _make_synthetic_smoke_corpus(n_items=64, n_views=n_views, seed=seed)
        eval_rows = _make_synthetic_smoke_corpus(n_items=32, n_views=2, seed=seed + 99)
        tokenizer = None
    else:
        if corpus_path is None and text_dataset is None:
            raise ValueError(
                "Supply text_dataset or a local corpus_path for non-smoke text training."
            )
        from transformers import AutoTokenizer

        cfg = TextModelConfig(
            mode=model_mode,
            init_revision="86b5e0934494bd15c9632b12f734a8a67f723594" if text_dataset is not None else None,
            local_files_only=offline,
            proj_hidden_dim=proj_hidden_dim,
            proj_out_dim=proj_out_dim,
            proj_layers=proj_layers,
            proj_norm=proj_norm,
            pooling=pooling,
            activation_checkpointing=activation_checkpointing,
            has_projector=has_projector,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            cfg.init_from, revision=cfg.init_revision, local_files_only=offline,
        )
        if text_dataset is not None:
            rows = [{"views": r["views"]} for r in groups["ssl"]]
            eval_rows = groups["test" if text_dataset_test else "val"]
        else:
            all_rows = _load_multiview_jsonl_or_parquet(Path(corpus_path))
            from benchmarks.text.dataset import PUBLISHED_DATASET_VERSION

            if any(
                r.get("dataset_version") == PUBLISHED_DATASET_VERSION for r in all_rows
            ):
                raise ValueError("Use --text-dataset for a joint bundle")
            eval_rows = all_rows[-512:]
            rows = all_rows[:-512]
        # Pre-tokenize corpus once for fast multi-view span cropping + [MASK]
        flat_all: list[str] = []
        counts: list[int] = []
        for r in rows:
            vs = r["views"]
            counts.append(len(vs))
            flat_all.extend(vs)
        enc_all = tokenizer(flat_all, add_special_tokens=False, truncation=True, max_length=cfg.max_length - 2)[
            "input_ids"
        ]
        tokenized_train = []
        pos = 0
        for cnt in counts:
            tokenized_train.append(enc_all[pos : pos + cnt])
            pos += cnt

    encoder = build_text_encoder(cfg).to(device)
    eval_a = [r["views"][0] for r in eval_rows]
    eval_b = [r["views"][1] for r in eval_rows]

    n_global_views = min(n_global_views, n_views)
    out: dict[str, Any] = {
        "suite": "text",
        "loss_name": loss_name,
        "loss_kwargs": dict(loss_kwargs or {}),
        "model_mode": cfg.mode,
        "proj_norm": proj_norm if has_projector else "identity",
        "proj_hidden_dim": int(cfg.proj_hidden_dim) if has_projector else 0,
        "proj_out_dim": int(proj_out_dim) if has_projector else int(encoder.embed_dim),
        "proj_layers": int(proj_layers) if has_projector else 0,
        "has_projector": bool(has_projector),
        "pooling": pooling,
        "batch_size": int(batch_size),
        "n_views": int(n_views),
        "n_global_views": n_global_views if tokenized_train is not None else None,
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
    if text_dataset is None:
        out["baseline_step0"] = evaluate_pure_text(step0_a, step0_b, texts_a=eval_a, texts_b=eval_b)
    else:
        out["text_dataset"] = {"manifest": MANIFEST_SHA256, "train_groups": len(rows), "baseline_split": "test" if text_dataset_test else "val"}
        out["baseline_step0"] = controls(rows, eval_rows, step0_a, step0_b)

        def score_text() -> dict:
            def encode(texts: list[str]) -> np.ndarray:
                return _encode_texts(
                    encoder, texts, tokenizer=tokenizer, device=device,
                    max_length=cfg.max_length, use_bf16=amp_enabled,
                )
            return evaluate(groups, anchors, encode, test=text_dataset_test)


    provenance = {"text_dataset": out["text_dataset"]} if text_dataset is not None else {}
    if loss_name == "step0":
        if text_dataset is not None:
            out["text_evaluation"] = score_text()
        if save_checkpoint_dir is not None:
            save_text_encoder_safetensors(encoder, save_checkpoint_dir, metadata={"loss_name": loss_name, "seed": seed, **provenance})
        return out

    if loss_name == "historical_sigreg_half_range":
        criterion: torch.nn.Module = HistoricalHalfRangeSIGRegLoss(**(loss_kwargs or {})).to(device)
    elif loss_name == "full_wristband_ref":
        criterion = FullWristbandRefLoss(**(loss_kwargs or {})).to(device)
    else:
        criterion = build_loss(loss_name, **(loss_kwargs or {})).to(device)

    if cfg.mode == "scratch_small":
        eff_lr = float(lr) if lr is not None else 3e-4
        bb_lr = float(backbone_lr) if backbone_lr is not None else eff_lr
        eff_wd = float(weight_decay) if weight_decay is not None else 5e-2
        eff_warmup_frac = float(warmup_frac) if warmup_frac is not None else 0.10
    else:
        eff_lr = float(lr) if lr is not None else 1e-3
        bb_lr = float(backbone_lr) if backbone_lr is not None else (5e-5 if cfg.mode == "warm_base" else eff_lr)
        eff_wd = float(weight_decay) if weight_decay is not None else 1e-2
        eff_warmup_frac = float(warmup_frac) if warmup_frac is not None else 0.05

    out["optimizer"] = {
        "lr": eff_lr,
        "backbone_lr": bb_lr,
        "weight_decay": eff_wd,
        "warmup_frac": eff_warmup_frac,
    }
    opt_groups = [{"params": encoder.backbone.parameters(), "lr": bb_lr, "weight_decay": eff_wd}]
    if encoder.projector is not None:
        opt_groups.append({"params": encoder.projector.parameters(), "lr": eff_lr, "weight_decay": eff_wd})
    optimizer = torch.optim.AdamW(opt_groups)

    rng = np.random.default_rng(seed + 1000)
    n_train = len(rows)
    clipped = 0
    last_loss = 0.0
    encoder.train()

    for step in range(1, steps + 1):
        warmup = max(1, int(eff_warmup_frac * steps))
        scale = (
            step / warmup
            if step <= warmup
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        )
        optimizer.param_groups[0]["lr"] = bb_lr * scale
        if len(optimizer.param_groups) > 1:
            optimizer.param_groups[1]["lr"] = eff_lr * scale

        idx = rng.integers(0, n_train, size=batch_size)
        if tokenizer is None or tokenized_train is None:
            flat_texts: list[str] = []
            for v in range(n_views):
                for i in idx:
                    v_list = rows[int(i)]["views"]
                    flat_texts.append(v_list[v % len(v_list)])
            input_ids, attn_mask = _simple_hash_tokenize(
                flat_texts, vocab_size=cfg.vocab_size, max_length=cfg.max_length
            )
        else:
            input_ids, attn_mask = _sample_cropped_token_views(
                tokenized_train,
                idx,
                n_views=n_views,
                n_global=n_global_views,
                gscale=gscale,
                lscale=lscale,
                mask_ratio=mask_ratio,
                cls_id=int(tokenizer.cls_token_id),
                sep_id=int(tokenizer.sep_token_id),
                mask_id=int(tokenizer.mask_token_id),
                pad_id=int(tokenizer.pad_token_id),
                max_length=cfg.max_length,
                rng=rng,
            )

        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if encoder.projector is None:
                proj = encoder.encode_backbone(input_ids, attn_mask)
            else:
                _, proj = encoder(input_ids, attn_mask)
        out_dim = encoder.embed_dim if encoder.projector is None else cfg.proj_out_dim
        views = proj.view(n_views, batch_size, out_dim)
        if step == 1 or step == steps or (step % 100 == 0):
            try:
                loss, l_metrics = criterion(views, return_metrics=True)
                rec = {"step": float(step)}
                for mk, mv in l_metrics.items():
                    rec[mk] = float(mv.detach().cpu().item()) if isinstance(mv, torch.Tensor) else float(mv)
                out.setdefault("loss_metrics_history", []).append(rec)
            except TypeError:
                loss = criterion(views)
        else:
            loss = criterion(views)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step} for {loss_name}: {loss.item()}")
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True))
        if not math.isfinite(gn):
            raise FloatingPointError(f"Non-finite grad norm at step {step} for {loss_name}")
        if gn > 1.0:
            clipped += 1
        optimizer.step()
        last_loss = float(loss.detach().cpu().item())

    out["training"] = {
        "final_loss": last_loss,
        "clip_rate": clipped / max(1, steps),
    }

    if save_checkpoint_dir is not None:
        save_text_encoder_safetensors(
            encoder,
            save_checkpoint_dir,
            metadata={
                **{key: out[key] for key in ("loss_name", "loss_kwargs", "seed", "n_views", "n_global_views")},
                **provenance,
                "steps": int(steps),
                "batch_size": int(batch_size),
                "clip_rate": out["training"]["clip_rate"],
            },
        )

    if text_dataset is not None:
        out["text_evaluation"] = score_text()
        return out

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

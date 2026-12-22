"""End-to-end shared matching ablation. Run from the repository root."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from benchmarks.common.artifacts import get_cache_dir
from benchmarks.common.runtime import compute_rankme_and_pr
from benchmarks.examples.shared_archive import checkpoint, diagnostic, export, probe
from benchmarks.text.evaluate import compute_csls_r10, evaluate_crossmodal_r10
from benchmarks.text.model import TextModelConfig, build_text_encoder
from benchmarks.text.train_and_eval import (
    _encode_texts,
    _load_multiview_jsonl_or_parquet,
    _sample_cropped_token_views,
)
from losses import build_loss, gaussian

SG = "shared_gaussianization"
ARMS = {
    name: (name, 8, 2)
    for name in (SG, "pair_sg", "shared_swd", "pair_shared_swd", "mmse_lw", "cc_pr")
}
ARMS.update(
    two=(SG, 2, 2), eight=(SG, 8, 8), all_ep=(SG, 8, 2), all_swd=("shared_swd", 8, 2)
)


def fetch(key: str, name: str) -> Path:
    sources = json.loads(Path("benchmarks/manifests/artifacts.json").read_text())[
        "text_datasets"
    ]

    src = sources[key]
    path = Path(
        hf_hub_download(
            src["repo_id"], name, repo_type="dataset", revision=src["revision"]
        )
    )

    if hashlib.sha256(path.read_bytes()).hexdigest() != src["file_sha256"][name]:
        raise ValueError(f"Checksum failed for {name}")
    return path


def pattern(text: str) -> tuple[str, ...]:
    first = text.strip().casefold().removeprefix("the time series exhibits ")
    return tuple(
        sorted(part.strip().casefold() for part in first.rstrip(".").split(";"))
    )


def data(order: dict | None = None) -> tuple:
    rows = _load_multiview_jsonl_or_parquet(
        fetch("corpus", "paraphrase_corpus.parquet")
    )
    if order is None:
        order = {}
    order["corpus_rows"] = len(rows)
    order["pure"] = []
    rng = np.random.default_rng(701)
    held = set()
    anchors = {}
    for split in ("a", "b"):
        anc = np.load(fetch("frozen_anchors", f"ts_anchors_split_{split}.npz"))
        texts, vectors = {}, {}
        seen, seen_y = set(), set()
        for k, n in (("test", 256), ("val", 128), ("fit", 512)):
            pool, y = anc[k + "_texts"].tolist(), anc[k + "_anchors"]
            idx = []
            for i in rng.permutation(len(pool)):
                key = pool[i].casefold().strip()
                if key in seen or y[i].tobytes() in seen_y:
                    continue
                seen.add(key)
                seen_y.add(y[i].tobytes())
                idx.append(i)
                if len(idx) == n:
                    break
            assert len(idx) == n
            order[f"{split}_{k}"] = list(map(int, idx))
            texts[k] = [pool[i] for i in idx]
            vectors["anchor_" + k] = y[idx]
        anchors[split] = (texts, vectors)
        held.update(seen)
        anc.close()

    pure = []
    patterns = {pattern(t) for t in held}
    for source_index, row in enumerate(rows[-512:], len(rows) - 512):
        a, b = row["views"][:2]
        keys = {v.casefold().strip() for v in row["views"]}
        if (
            a.casefold().strip() != b.casefold().strip()
            and not keys.intersection(held)
            and pattern(row["views"][0]) not in patterns
        ):
            patterns.add(pattern(row["views"][0]))
            held.update(keys)
            pure.append((a, b))
            order["pure"].append(source_index)
        if len(pure) == 256:
            break
    assert len(pure) == 256
    train = [
        r["views"]
        for r in rows[:-512]
        if pattern(r["views"][0]) not in patterns
        and not any(v.casefold().strip() in held for v in r["views"])
    ]
    train = list(dict.fromkeys(tuple(row) for row in train))
    return train, list(zip(*pure, strict=True)), anchors


def diagnostics(z, ng, c):
    u = torch.nn.functional.normalize(z.detach().double(), dim=-1, eps=1e-8)
    cos = torch.einsum("ibd,jbd->ij", u, u) / z.shape[1]
    lengths = u.mean(0).norm(dim=-1)
    res = dict(
        q=float(lengths.square().mean()),
        length=float(lengths.mean()),
        dz=float(z.grad.norm()),
    )
    if c:
        res.update(
            dc=float(torch.stack([x.grad for x in c]).norm()),
            used_q=float(torch.stack([x.detach() for x in c]).square().sum(-1).mean()),
        )
    i, j = torch.triu_indices(len(z), len(z), 1, device=z.device)
    for key, mask in (("gg", j < ng), ("gl", (i < ng) & (j >= ng)), ("ll", i >= ng)):
        if mask.any():
            res[key] = float(cos[i[mask], j[mask]].mean())
    return res


def run(
    arm: str,
    regime: str,
    seed: int,
    steps: int,
    device: str,
    archive: Path | None = None,
) -> dict:
    root = archive or get_cache_dir() / "shared-text" / f"{seed}-{regime}-{arm}"
    if root.exists():
        raise FileExistsError(f"Use a fresh archive path instead of {root}")
    commit = (
        os.environ.get("SHARED_TEXT_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    )
    cuda = device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    scratch = regime == "scratch"
    batch = 32 if scratch else 128
    lr, head_lr, wd, warm = (
        (3e-4, 3e-4, 0.05, 0.10) if scratch else (5e-5, 1e-3, 0.01, 0.05)
    )
    cfg = TextModelConfig(
        mode="scratch_small" if scratch else "warm_base",
        proj_norm="batch" if regime == "bn" else "layer",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.init_from)
    order = {}
    train, pure, anchors = data(order)
    assert all(len(row) == 6 for row in train)
    if arm != "zero" and steps < 2:
        raise ValueError("timing requires at least two training steps")
    model = build_text_encoder(cfg).to(device)
    raw = tokenizer(
        [row[0] for row in train[:128]],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    tokens_probe = {k: raw[k].to(device) for k in ("input_ids", "attention_mask")}
    rank_trace = [probe(model, tokens_probe, 0)]
    out = dict(
        arm=arm,
        regime=regime,
        seed=seed,
        steps=0 if arm == "zero" else steps,
        batch=batch,
        device=device,
        train_rows=len(train),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name() if cuda else None,
    )
    if arm != "zero":
        name, v, ng = ARMS[arm]
        loss_kwargs = {"n_global": ng, "floor": "exact_b1"} if name == "cc_pr" else {}
        out.update(n_views=v, n_global_views=ng, loss_kwargs=loss_kwargs)
        criterion = build_loss(name, **loss_kwargs).to(device)
        ids = tokenizer([s for row in train for s in row], add_special_tokens=False)[
            "input_ids"
        ]
        pools = [ids[i : i + 6] for i in range(0, len(ids), 6)]
        opt = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters()},
                {"params": model.projector.parameters()},
            ],
            weight_decay=wd,
        )
        rng = np.random.default_rng(seed + 1000)
        model.train()
        history, elapsed, edges = [], [], []
        clipped = tokens = padded = 0
        for step in range(1, steps + 1):
            w = max(1, int(warm * steps))
            scale = (
                step / w
                if step <= w
                else 0.525 + 0.475 * math.cos(math.pi * (step - w) / max(1, steps - w))
            )
            opt.param_groups[0]["lr"] = lr * scale
            opt.param_groups[1]["lr"] = head_lr * scale
            idx = rng.choice(len(train), batch, replace=False)
            x, m = _sample_cropped_token_views(
                pools,
                idx,
                n_views=v,
                n_global=ng,
                gscale=(0.5, 1.0),
                lscale=(0.15, 0.5),
                mask_ratio=0.15,
                cls_id=tokenizer.cls_token_id,
                sep_id=tokenizer.sep_token_id,
                mask_id=tokenizer.mask_token_id,
                pad_id=tokenizer.pad_token_id,
                max_length=cfg.max_length,
                rng=np.random.default_rng([seed, step, 1]),
            )
            tokens += int(m.sum())
            padded += m.numel()
            torch.manual_seed(seed * 100000 + step)
            kw = {}
            if name not in ("mmse_lw", "cc_pr"):
                kw = {
                    key + "_generator": torch.Generator(device=device).manual_seed(
                        seed * 1000000 + step * 10 + i
                    )
                    for i, key in enumerate(("edge", "radius", "slice"))
                }
                if name.startswith("pair"):
                    replay = torch.Generator(device=device).manual_seed(
                        seed * 1000000 + step * 10
                    )
                    edges.append(
                        torch.randperm(v, device=device, generator=replay)[:2].tolist()
                    )
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=cuda):
                features, proj = model(x.to(device), m.to(device))
            features.retain_grad()
            z = proj.float().reshape(v, batch, -1)
            z.retain_grad()
            # Observe the actual centroid before scaling without changing the loss API.
            c = []
            draw = gaussian._shared_draw

            def capture(*args, draw=draw, c=c, **kwargs):
                centroid, y = draw(*args, **kwargs)
                centroid.retain_grad()
                c.append(centroid)
                return centroid, y

            with patch.object(gaussian, "_shared_draw", capture):
                if arm in ("all_ep", "all_swd"):
                    # Hold radius and slice draws fixed across edges. This removes
                    # only the conditional edge-sampling noise of the pair arms.
                    costs = []
                    for i, j in combinations(range(v), 2):
                        pair = torch.stack((z[i], z[j]))
                        costs.append(
                            criterion(
                                pair, **{k: g.clone_state() for k, g in kw.items()}
                            )
                        )
                    loss = torch.stack(costs).mean()
                else:
                    loss = criterion(z, **kw)
            loss.backward()
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
            )
            clipped += int(norm > 1)
            opt.step()
            if cuda:
                torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - start)
            if step in (1, 20) or step % 100 == 0:
                print(
                    regime,
                    arm,
                    step,
                    round(statistics.median(elapsed) * 1000, 2),
                    float(loss.detach()),
                    file=sys.stderr,
                    flush=True,
                )
            history.append(
                dict(
                    step=step,
                    loss=float(loss.detach()),
                    dh=float(features.grad.norm()),
                    **diagnostics(z, ng, c),
                )
            )
            if step % 100 == 0:
                rank_trace.append(probe(model, tokens_probe, step))
        out.update(
            history=history,
            edges=edges,
            tokens=tokens,
            padded=padded,
            clip=clipped / steps,
            median_ms=1000 * statistics.median(elapsed[1:]),
            peak_bytes=torch.cuda.max_memory_allocated() if cuda else None,
        )

        del opt, features, proj, z, loss
        model.zero_grad(set_to_none=True)

    out["train_rank"] = rank_trace
    meta = {k: v for k, v in out.items() if k not in ("edges", "history", "train_rank")}
    meta.update(
        commit=commit,
        backbone_lr=lr,
        projector_lr=head_lr,
        weight_decay=wd,
        warmup=warm,
        optimizer="AdamW",
        clip_norm=1.0,
        decay="cosine to 5%",
        global_scale=[0.5, 1.0],
        local_scale=[0.15, 0.5],
        mask_probability=0.15,
        train_order_sha256=hashlib.sha256(
            json.dumps(train, ensure_ascii=False).encode()
        ).hexdigest(),
        sources=json.loads(Path("benchmarks/manifests/artifacts.json").read_text())[
            "text_datasets"
        ],
    )
    checkpoint(root, model, tokenizer, meta)
    (root / "diagnostic_order.json").write_text(json.dumps(order) + "\n")

    def encode(texts):
        return _encode_texts(
            model,
            list(texts),
            tokenizer=tokenizer,
            device=torch.device(device),
            batch_size=128,
            use_bf16=cuda,
        )

    model.eval()
    a, b = map(encode, pure)
    for key, texts, x in zip(("pure_a", "pure_b"), pure, (a, b), strict=True):
        diagnostic(root, key, texts, x)
    with torch.no_grad():
        p = model.projector(torch.from_numpy(a).to(device)).cpu().numpy()
    out["ranks"] = [compute_rankme_and_pr(t)["rankme"] for t in (a, p)]
    hits = {k: [] for k in ("text", "a", "b")}
    out["text"] = compute_csls_r10(a, b, hits=hits["text"])
    for split, (texts, vectors) in anchors.items():
        encoded = {k: encode(t) for k, t in texts.items()}
        for k, x in encoded.items():
            diagnostic(root, f"{split}_{k}", texts[k], x)
        out[split] = evaluate_crossmodal_r10(
            **{"text_" + k: x for k, x in encoded.items()},
            **vectors,
            hits=hits[split],
        )
    out["hits"] = hits
    (root / "diagnostics.json").write_text(json.dumps(out, allow_nan=False) + "\n")
    export(root, device, commit)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=[*ARMS, "zero"])
    parser.add_argument("regime", choices=["scratch", "ln", "bn"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--archive", type=Path)
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))
